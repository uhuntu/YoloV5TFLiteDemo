package com.example.yolov5tflitedemo

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.nio.ByteBuffer
import java.nio.ByteOrder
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

class YoloV5TfliteDetector(
    private val context: Context,
    modelAssetName: String,
    useGpu: Boolean
) : AutoCloseable {

    companion object {
        private const val IN_SIZE = 640
        private const val OUTPUT_BOXES = 25200
        private const val NC = 6
        private const val OUTPUT_DIM = 5 + NC // xywh + obj + classes
        private val LABELS = listOf("apple", "orange", "peach", "banana", "mango", "lemon")
    }

    private val gpuDelegate: GpuDelegate? = if (useGpu) runCatching { GpuDelegate() }.getOrNull() else null
    private val interpreter: Interpreter

    init {
        val model = Assets.readBytes(context, modelAssetName)
        val opts = Interpreter.Options().apply {
            setNumThreads(4)
            gpuDelegate?.let { addDelegate(it) }
        }
        val modelBuffer = ByteBuffer.allocateDirect(model.size).order(ByteOrder.nativeOrder())
        modelBuffer.put(model)
        modelBuffer.rewind()
        interpreter = Interpreter(modelBuffer, opts)

        // Sanity log (optional)
        // println("input=" + interpreter.getInputTensor(0).shape().contentToString())
        // println("output=" + interpreter.getOutputTensor(0).shape().contentToString())
    }

    fun detect(src: Bitmap, confTh: Float = 0.25f, iouTh: Float = 0.45f): List<Detection> {
        val origW = src.width
        val origH = src.height

        // 1) preprocess: resize to 640x640, NHWC float32
        val input = bitmapToNHWCFloatBuffer(src, IN_SIZE)

        // 2) output buffer: [1,25200,11]
        val output = Array(1) { Array(OUTPUT_BOXES) { FloatArray(OUTPUT_DIM) } }

        // 3) run
        interpreter.run(input, output)

        // 4) decode
        val dets640 = decode(output, confTh, iouTh)

        // 5) scale back to original (since we did direct resize)
        val sx = origW.toFloat() / IN_SIZE
        val sy = origH.toFloat() / IN_SIZE
        return dets640.map { d ->
            d.copy(
                x1 = d.x1 * sx, x2 = d.x2 * sx,
                y1 = d.y1 * sy, y2 = d.y2 * sy
            )
        }.sortedByDescending { it.score }
    }

    /**
     * Create a direct ByteBuffer input (NHWC float32).
     * NOTE: The exported model expects input shape (1,640,640,3).
     */
    private fun bitmapToNHWCFloatBuffer(src: Bitmap, size: Int): ByteBuffer {
        val bmp = Bitmap.createScaledBitmap(src, size, size, true)
        val buffer = ByteBuffer.allocateDirect(1 * size * size * 3 * 4).order(ByteOrder.nativeOrder())

        val pixels = IntArray(size * size)
        bmp.getPixels(pixels, 0, size, 0, 0, size, size)

        var idx = 0
        for (y in 0 until size) {
            for (x in 0 until size) {
                val p = pixels[idx++]
                val r = ((p shr 16) and 0xFF) / 255f
                val g = ((p shr 8) and 0xFF) / 255f
                val b = (p and 0xFF) / 255f
                buffer.putFloat(r)
                buffer.putFloat(g)
                buffer.putFloat(b)
            }
        }
        buffer.rewind()
        return buffer
    }

    private fun decode(
        output: Array<Array<FloatArray>>,
        confTh: Float,
        iouTh: Float
    ): List<Detection> {
        val cand = ArrayList<Detection>(200)

        for (i in 0 until OUTPUT_BOXES) {
            val row = output[0][i]
            val rawX = row[0]
            val rawY = row[1]
            val rawW = row[2]
            val rawH = row[3]
            val isNormalized = rawW <= 1.5f && rawH <= 1.5f && rawX <= 1.5f && rawY <= 1.5f
            val x = if (isNormalized) rawX * IN_SIZE else rawX
            val y = if (isNormalized) rawY * IN_SIZE else rawY
            val w = if (isNormalized) rawW * IN_SIZE else rawW
            val h = if (isNormalized) rawH * IN_SIZE else rawH
            val obj = row[4]

            var bestC = 0
            var bestP = row[5]
            for (c in 1 until NC) {
                val p = row[5 + c]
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
        return nms(cand, iouTh)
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

    private fun nms(dets: List<Detection>, iouTh: Float): List<Detection> {
        val sorted = dets.sortedByDescending { it.score }.toMutableList()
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
