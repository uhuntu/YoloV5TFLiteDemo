package com.example.yolov5tflitedemo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory

object Assets {
    fun readBytes(context: Context, assetName: String): ByteArray {
        context.assets.open(assetName).use { return it.readBytes() }
    }

    fun readBitmap(context: Context, assetName: String): Bitmap {
        context.assets.open(assetName).use { input ->
            return BitmapFactory.decodeStream(input)
                ?: throw IllegalArgumentException("Failed to decode bitmap from asset: $assetName")
        }
    }
}
