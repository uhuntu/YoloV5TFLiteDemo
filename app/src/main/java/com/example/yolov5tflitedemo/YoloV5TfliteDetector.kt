package com.example.yolov5tflitedemo

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Arrays
import kotlin.math.max
import kotlin.math.min

data class Detection(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val score: Float,
    val cls: Int,
    val label: String
)

data class Perf(
    val preMs: Long,
    val runMs: Long,
    val postMs: Long,
    val totalMs: Long
)

class YoloV5TfliteDetector(
    private val context: Context,
    modelAssetName: String,
    useGpu: Boolean
) : AutoCloseable {

    companion object {
        private const val TAG = "YoloV5TfliteDetector"
        private const val NC = 6
        private val LABELS = listOf("apple", "orange", "peach", "banana", "mango", "lemon")
        private const val NMS_TOPK = 300
    }

    private val gpuDelegate: GpuDelegate? = if (useGpu) runCatching { GpuDelegate() }.getOrNull() else null
    private val interpreter: Interpreter
    private val inputSize: Int
    private val inputBuffer: ByteBuffer
    private val pixels: IntArray
    private val outputBoxes: Int
    private val outputDim: Int
    private val outputBuffer: ByteBuffer
    private val outputFlat: FloatArray

    init {
        val model = Assets.readBytes(context, modelAssetName)
        val opts = Interpreter.Options().apply {
            setNumThreads(4)
            setUseXNNPACK(true)
            gpuDelegate?.let { addDelegate(it) }
        }
        val modelBuffer = ByteBuffer.allocateDirect(model.size).order(ByteOrder.nativeOrder())
        modelBuffer.put(model)
        modelBuffer.rewind()
        interpreter = Interpreter(modelBuffer, opts)

        Log.i(TAG, "loadModel>>Model input tensor shape: " + Arrays.toString(interpreter.getInputTensor(0).shape()))
        Log.i(TAG, "loadModel>>Model output tensor shape: " + Arrays.toString(interpreter.getOutputTensor(0).shape()))

        val inShape = interpreter.getInputTensor(0).shape()
        require(inShape.size == 4) { "Unexpected input shape: ${inShape.contentToString()}" }
        require(inShape[1] == inShape[2]) { "Non-square input: ${inShape.contentToString()}" }
        inputSize = inShape[1]
        inputBuffer = ByteBuffer.allocateDirect(1 * inputSize * inputSize * 3 * 4)
            .order(ByteOrder.nativeOrder())
        pixels = IntArray(inputSize * inputSize)

        val outShape = interpreter.getOutputTensor(0).shape()
        require(outShape.size == 3) { "Unexpected output shape: ${outShape.contentToString()}" }
        outputBoxes = outShape[1]
        outputDim = outShape[2]
        require(outputDim >= 6) { "Unexpected output dim: $outputDim" }
        outputBuffer = ByteBuffer.allocateDirect(outputBoxes * outputDim * 4).order(ByteOrder.nativeOrder())
        outputFlat = FloatArray(outputBoxes * outputDim)

        // Sanity log (optional)
        // println("input=" + interpreter.getInputTensor(0).shape().contentToString())
        // println("output=" + interpreter.getOutputTensor(0).shape().contentToString())
    }

    fun detect(src: Bitmap, confTh: Float = 0.25f, iouTh: Float = 0.45f): Pair<List<Detection>, Perf> {
        val tAll0 = SystemClock.uptimeMillis()
        val origW = src.width
        val origH = src.height

        val t0 = SystemClock.uptimeMillis()
        // 1) preprocess: resize to model input, NHWC float32
        val input = bitmapToNHWCFloatBufferReuse(src, inputSize)
        val t1 = SystemClock.uptimeMillis()

        // 2) output buffer: direct ByteBuffer matching tensor shape
        // 3) run
        val t2 = SystemClock.uptimeMillis()
        outputBuffer.rewind()
        interpreter.run(input, outputBuffer)
        outputBuffer.rewind()
        outputBuffer.asFloatBuffer().get(outputFlat)
        val t3 = SystemClock.uptimeMillis()

        // 4) decode
        val dets640 = decodeFlat(outputFlat, confTh, iouTh)
        val t4 = SystemClock.uptimeMillis()

        // 5) scale back to original (since we did direct resize)
        val sx = origW.toFloat() / inputSize
        val sy = origH.toFloat() / inputSize
        val wMax = origW.toFloat() - 1f
        val hMax = origH.toFloat() - 1f
        fun clamp(v: Float, lo: Float, hi: Float) = max(lo, min(v, hi))

        val out = dets640.map { d ->
            d.copy(
                x1 = clamp(d.x1 * sx, 0f, wMax),
                y1 = clamp(d.y1 * sy, 0f, hMax),
                x2 = clamp(d.x2 * sx, 0f, wMax),
                y2 = clamp(d.y2 * sy, 0f, hMax)
            )
        }.sortedByDescending { it.score }

        val tAll1 = SystemClock.uptimeMillis()
        val perf = Perf(
            preMs = (t1 - t0),
            runMs = (t3 - t2),
            postMs = (tAll1 - t3),
            totalMs = (tAll1 - tAll0)
        )
        return out to perf
    }

    /**
     * Create a direct ByteBuffer input (NHWC float32).
     * NOTE: The exported model expects input shape (1, inputSize, inputSize, 3).
     */
    private fun bitmapToNHWCFloatBufferReuse(src: Bitmap, size: Int): ByteBuffer {
        val bmp = Bitmap.createScaledBitmap(src, size, size, true)
        inputBuffer.rewind()
        bmp.getPixels(pixels, 0, size, 0, 0, size, size)

        var idx = 0
        for (y in 0 until size) {
            for (x in 0 until size) {
                val p = pixels[idx++]
                val r = ((p shr 16) and 0xFF) / 255f
                val g = ((p shr 8) and 0xFF) / 255f
                val b = (p and 0xFF) / 255f
                inputBuffer.putFloat(r)
                inputBuffer.putFloat(g)
                inputBuffer.putFloat(b)
            }
        }
        inputBuffer.rewind()
        return inputBuffer
    }

    private fun decodeFlat(
        out: FloatArray,
        confTh: Float,
        iouTh: Float
    ): List<Detection> {
        val cand = ArrayList<Detection>(200)
        val classCount = max(0, outputDim - 5).coerceAtMost(NC)

        for (i in 0 until outputBoxes) {
            val base = i * outputDim
            val rawX = out[base + 0]
            val rawY = out[base + 1]
            val rawW = out[base + 2]
            val rawH = out[base + 3]
            val isNormalized = rawW <= 1.5f && rawH <= 1.5f && rawX <= 1.5f && rawY <= 1.5f
            val x = if (isNormalized) rawX * inputSize else rawX
            val y = if (isNormalized) rawY * inputSize else rawY
            val w = if (isNormalized) rawW * inputSize else rawW
            val h = if (isNormalized) rawH * inputSize else rawH
            val obj = out[base + 4]

            var bestC = 0
            var bestP = out[base + 5]
            for (c in 1 until classCount) {
                val p = out[base + 5 + c]
                if (p > bestP) { bestP = p; bestC = c }
            }

            val score = obj * bestP
            if (score < confTh) continue

            val x1 = x - w / 2f
            val y1 = y - h / 2f
            val x2 = x + w / 2f
            val y2 = y + h / 2f

            cand.add(
                Detection(
                    x1 = x1, y1 = y1, x2 = x2, y2 = y2,
                    score = score,
                    cls = bestC,
                    label = LABELS.getOrElse(bestC) { bestC.toString() }
                )
            )
        }
        val top = cand.sortedByDescending { it.score }.let { list ->
            if (list.size > NMS_TOPK) list.subList(0, NMS_TOPK) else list
        }
        return nmsAlreadySorted(top, iouTh)
    }

    private fun iou(a: Detection, b: Detection): Float {
        val ix1 = max(a.x1, b.x1)
        val iy1 = max(a.y1, b.y1)
        val ix2 = min(a.x2, b.x2)
        val iy2 = min(a.y2, b.y2)
        val iw = max(0f, ix2 - ix1)
        val ih = max(0f, iy2 - iy1)
        val inter = iw * ih
        val areaA = max(0f, a.x2 - a.x1) * max(0f, a.y2 - a.y1)
        val areaB = max(0f, b.x2 - b.x1) * max(0f, b.y2 - b.y1)
        return inter / (areaA + areaB - inter + 1e-6f)
    }

    private fun nmsAlreadySorted(detsSorted: List<Detection>, iouTh: Float): List<Detection> {
        val sorted = detsSorted.toMutableList()
        val out = mutableListOf<Detection>()
        while (sorted.isNotEmpty()) {
            val best = sorted.removeAt(0)
            out.add(best)
            val it = sorted.iterator()
            while (it.hasNext()) {
                val d = it.next()
                if (d.cls == best.cls && iou(d, best) > iouTh) it.remove()
            }
        }
        return out
    }

    override fun close() {
        interpreter.close()
        gpuDelegate?.close()
    }
}
