package com.example.yolov5tflitedemo

import android.graphics.*
import android.os.Bundle
import android.os.SystemClock
import androidx.appcompat.app.AppCompatActivity
import com.example.yolov5tflitedemo.databinding.ActivityMainBinding

class MainActivity : AppCompatActivity() {

    private lateinit var vb: ActivityMainBinding

    private val modelName = "best_repacked-fp16.tflite"
    private val testImageName = "test_banana.jpg"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        vb = ActivityMainBinding.inflate(layoutInflater)
        setContentView(vb.root)

        appendLog(
            "Assets required:\n" +
                "  - $modelName\n" +
                "  - $testImageName\n" +
                "Put them in: app/src/main/assets/\n"
        )

        vb.btnRunCpu.setOnClickListener { run(useGpu = false) }
        vb.btnRunGpu.setOnClickListener { run(useGpu = true) }

        // show original image if present
        runCatching {
            val bmp = Assets.readBitmap(this, testImageName)
            vb.ivPreview.setImageBitmap(bmp)
        }
    }

    private fun run(useGpu: Boolean) {
        vb.btnRunCpu.isEnabled = false
        vb.btnRunGpu.isEnabled = false
        vb.tvLog.text = ""

        try {
            val bmp = Assets.readBitmap(this, testImageName)
            val detector = YoloV5TfliteDetector(
                context = this,
                modelAssetName = modelName,
                useGpu = useGpu
            )

            val (dets, perf) = detector.detect(bmp)

            appendLog("Mode: " + (if (useGpu) "GPU" else "CPU"))
            appendLog("Preprocess: ${perf.preMs} ms")
            appendLog("TFLite run: ${perf.runMs} ms")
            appendLog("Postprocess: ${perf.postMs} ms")
            appendLog("Total: ${perf.totalMs} ms")
            appendLog("Detections: ${dets.size}\n")

            dets.take(10).forEach { d ->
                appendLog("${d.label} score=${"%.3f".format(d.score)} box=(${String.format("%.3f", d.x1)},${String.format("%.3f", d.y1)})-(${String.format("%.3f", d.x2)},${String.format("%.3f", d.y2)})")
            }

            val drawn = drawDetections(bmp, dets)
            vb.ivPreview.setImageBitmap(drawn)

            detector.close()
        } catch (e: Exception) {
            appendLog("ERROR: ${e.message}")
            appendLog(e.stackTraceToString())
        } finally {
            vb.btnRunCpu.isEnabled = true
            vb.btnRunGpu.isEnabled = true
        }
    }

    private fun appendLog(s: String) {
        vb.tvLog.append(s + "\n")
    }

    private fun drawDetections(src: Bitmap, dets: List<Detection>): Bitmap {
        val out = src.copy(Bitmap.Config.ARGB_8888, true)
        val c = Canvas(out)
        val boxPaint = Paint().apply {
            style = Paint.Style.STROKE
            strokeWidth = 4f
            isAntiAlias = true
        }
        val textPaint = Paint().apply {
            style = Paint.Style.FILL
            textSize = 36f
            typeface = Typeface.MONOSPACE
            isAntiAlias = true
        }
        dets.forEach { d ->
            val r = RectF(d.x1, d.y1, d.x2, d.y2)
            c.drawRect(r, boxPaint)
            c.drawText("${d.label} ${"%.2f".format(d.score)}", d.x1, maxOf(40f, d.y1 - 10f), textPaint)
        }
        return out
    }
}
