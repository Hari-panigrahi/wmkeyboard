package com.wasimaster.wmkeyboard.core.voice.tinyasr

import com.wasimaster.wmkeyboard.core.voice.VoiceStream
import com.wasimaster.wmkeyboard.core.voice.executorch.EtEngine
import com.wasimaster.wmkeyboard.core.voice.executorch.EtModel
import com.wasimaster.wmkeyboard.core.voice.executorch.EtStore
import io.github.cayde6.tinyasr.Model
import io.github.cayde6.tinyasr.RecognitionEvent
import io.github.cayde6.tinyasr.StreamingRecognizer
import io.github.cayde6.tinyasr.Word
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.asCoroutineDispatcher
import java.io.File
import java.util.concurrent.Executors

/**
 * Offline Telegram TinyASR dictation via `io.github.cayde-6:tinyasr` (Apache-2.0):
 * quantized INT4 Zipformer language packs (~30–38 MiB each, 75 languages) with
 * built-in punctuation, capitalization, and Silero VAD running on CPU.
 *
 * One [Model] stays open between phrases until another takes its place or
 * [release] runs on memory trim. Every call runs on [dispatcher].
 */
object TinyAsrEngine {

    private const val VAD_FILE = "silero_vad.onnx"
    private const val DEFAULT_THREADS = 2

    val dispatcher: CoroutineDispatcher = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "wm-tinyasr").apply { isDaemon = true }
    }.asCoroutineDispatcher()

    private var openModel: Model? = null
    private var openDir: String? = null
    private var liveStreams = 0

    /** Whether a TinyASR model is open right now. Any thread. */
    @Volatile
    var isOpen: Boolean = false
        private set

    /** The model folder loaded right now, or null; for the Resources screen. Any thread. */
    fun loadedModel(): File? = openDir?.takeIf { isOpen }?.let(::File)

    /** Opens [model] ahead of a phrase. Throws when it will not load. */
    fun warm(filesDir: File, model: EtModel) {
        modelFor(filesDir, model)
    }

    /** A fresh live phrase on [model] for the best matching language in [languageIds]. */
    fun newStream(filesDir: File, model: EtModel, languageIds: List<String> = emptyList()): TinyAsrStream {
        val loaded = modelFor(filesDir, model)
        val lang = pickLanguage(loaded.languages, model.languages, languageIds)
        val recognizer = loaded.makeStreamingRecognizer(language = lang)
        liveStreams++
        return TinyAsrStream(recognizer) { liveStreams-- }
    }

    /** Closes the open model unless a stream still uses it. On [dispatcher] only. */
    fun release() {
        if (liveStreams > 0) return
        openModel?.let { runCatching { it.close() } }
        openModel = null
        openDir = null
        isOpen = false
    }

    private fun modelFor(filesDir: File, wanted: EtModel): Model {
        require(wanted.engine == EtEngine.TINYASR)
        val dir = EtStore.dir(filesDir, wanted)
        val current = openModel
        if (current != null && openDir == dir.path) return current
        check(liveStreams == 0) { "a TinyASR phrase is still open" }
        current?.let { runCatching { it.close() } }
        openModel = null
        openDir = null
        isOpen = false

        val asrName = wanted.files.firstOrNull { it.name.endsWith(".tzf.gz") || it.name.endsWith(".tzf") }
            ?.name?.removeSuffix(".gz")
            ?: error("${wanted.label} has no .tzf model file")
        val asrFile = File(dir, asrName)
        val vadFile = File(dir, VAD_FILE)
        check(asrFile.isFile && vadFile.isFile) { "${wanted.label} files are missing" }
        val loaded = Model(asrFile = asrFile, vadFile = vadFile, threads = DEFAULT_THREADS)
        openModel = loaded
        openDir = dir.path
        isOpen = true
        return loaded
    }

    private fun pickLanguage(
        nativeLangs: List<String>,
        modelLangs: Set<String>,
        requested: List<String>,
    ): String {
        val available = nativeLangs.ifEmpty { modelLangs.toList() }
        if (available.isEmpty()) return "en"
        val byNorm = available.associateBy { normalize(it) }
        for (raw in requested) {
            val norm = normalize(raw)
            byNorm[norm]?.let { return it }
            val base = norm.substringBefore('-')
            byNorm[base]?.let { return it }
            available.firstOrNull { normalize(it).substringBefore('-') == base }?.let { return it }
        }
        return available.first()
    }

    private fun normalize(tag: String): String = tag.trim().lowercase().replace('_', '-')
}

/**
 * One phrase through a TinyASR [StreamingRecognizer]. Keeps committed words and
 * live partial hypotheses separated so [text] stays responsive and [finish]
 * flushes the final punctuated output.
 */
class TinyAsrStream internal constructor(
    private var recognizer: StreamingRecognizer?,
    private val onClose: () -> Unit,
) : VoiceStream, AutoCloseable {

    private val committed = ArrayList<Word>()
    private var partialOpen: List<Word> = emptyList()
    private var partialTail: List<Word> = emptyList()

    override fun feed(chunk: FloatArray, count: Int) {
        val r = recognizer ?: return
        if (count <= 0) return
        val pcm = sanitizedSlice(chunk, count)
        applyEvents(r.push(pcm))
    }

    override fun text(): String {
        val combined = ArrayList<Word>(committed.size + partialOpen.size + partialTail.size)
        combined.addAll(committed)
        combined.addAll(partialOpen)
        combined.addAll(partialTail)
        return Word.render(combined)
    }

    override fun finish(): String {
        val r = recognizer ?: return text()
        applyEvents(r.finish())
        val final = if (committed.isNotEmpty()) Word.render(committed) else text()
        close()
        return final
    }

    override fun close() {
        val r = recognizer ?: return
        recognizer = null
        runCatching { r.close() }
        onClose()
    }

    private fun applyEvents(events: List<RecognitionEvent>) {
        if (events.isEmpty()) return
        for (event in events) {
            when (event) {
                is RecognitionEvent.Commit -> {
                    committed.addAll(event.words)
                    partialOpen = emptyList()
                    partialTail = emptyList()
                }
                is RecognitionEvent.Replace -> {
                    committed.clear()
                    committed.addAll(event.words)
                    partialOpen = emptyList()
                    partialTail = emptyList()
                }
                is RecognitionEvent.Partial -> {
                    partialOpen = event.open
                    partialTail = event.tail
                }
                is RecognitionEvent.EndOfUtterance, is RecognitionEvent.Unknown -> Unit
            }
        }
    }

    private fun sanitizedSlice(src: FloatArray, count: Int): FloatArray {
        val n = count.coerceAtMost(src.size)
        val out = FloatArray(n)
        for (i in 0 until n) {
            val s = src[i]
            out[i] = if (s.isFinite()) s.coerceIn(-1f, 1f) else 0f
        }
        return out
    }
}
