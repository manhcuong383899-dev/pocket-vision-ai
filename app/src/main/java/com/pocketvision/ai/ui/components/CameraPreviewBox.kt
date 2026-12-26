package com.pocketvision.ai.ui.components

import android.graphics.Bitmap
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Cameraswitch
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.pocketvision.ai.ml.FeatureExtractor
import com.pocketvision.ai.ui.theme.AccentCyan
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference

/**
 * Lifecycle-aware CameraX viewfinder with real-time frame stream & zero-shutter-lag snapshot buffer.
 */
@Composable
fun CameraPreviewBox(
    useFrontCamera: Boolean,
    onToggleLens: () -> Unit,
    latestBitmapHolder: AtomicReference<Bitmap?>,
    onStreamFrame: ((() -> Bitmap) -> Unit)? = null,
    reticleColor: Color = AccentCyan,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val currentStreamCallback by rememberUpdatedState(onStreamFrame)
    val currentUseFront by rememberUpdatedState(useFrontCamera)

    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }

    val analyzerExecutor = remember { Executors.newSingleThreadExecutor() }

    DisposableEffect(Unit) {
        onDispose {
            runCatching {
                ProcessCameraProvider.getInstance(context).get().unbindAll()
            }
            analyzerExecutor.shutdown()
        }
    }

    LaunchedEffect(useFrontCamera, lifecycleOwner) {
        val providerFuture = ProcessCameraProvider.getInstance(context)
        providerFuture.addListener({
            val cameraProvider = runCatching { providerFuture.get() }.getOrNull() ?: return@addListener
            val preview = Preview.Builder().build().also {
                it.surfaceProvider = previewView.surfaceProvider
            }

            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also { imageAnalysis ->
                    imageAnalysis.setAnalyzer(analyzerExecutor) { proxy ->
                        try {
                            val bmp = FeatureExtractor.imageProxyToUprightBitmap(
                                imageProxy = proxy,
                                mirrorHorizontally = currentUseFront
                            )
                            latestBitmapHolder.set(bmp)
                            currentStreamCallback?.invoke { bmp }
                        } catch (_: Exception) {
                        } finally {
                            proxy.close()
                        }
                    }
                }

            val selector = if (useFrontCamera) {
                CameraSelector.DEFAULT_FRONT_CAMERA
            } else {
                CameraSelector.DEFAULT_BACK_CAMERA
            }

            runCatching {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    lifecycleOwner,
                    selector,
                    preview,
                    analysis
                )
            }.onFailure {
                // Fallback if device only has one camera
                runCatching {
                    cameraProvider.unbindAll()
                    cameraProvider.bindToLifecycle(
                        lifecycleOwner,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        preview,
                        analysis
                    )
                }
            }
        }, ContextCompat.getMainExecutor(context))
    }

    Box(
        modifier = modifier
            .clip(RoundedCornerShape(20.dp))
            .background(Color.Black)
    ) {
        AndroidView(
            factory = { previewView },
            modifier = Modifier.fillMaxSize()
        )

        // Neural Studio HUD Targeting Reticle
        Canvas(modifier = Modifier.fillMaxSize()) {
            val pad = size.minDimension * 0.16f
            val corner = 26.dp.toPx()
            val stroke = 3.dp.toPx()
            val left = pad
            val top = pad
            val right = size.width - pad
            val bottom = size.height - pad

            // Top-Left
            drawLine(reticleColor, Offset(left, top), Offset(left + corner, top), stroke, StrokeCap.Round)
            drawLine(reticleColor, Offset(left, top), Offset(left, top + corner), stroke, StrokeCap.Round)
            // Top-Right
            drawLine(reticleColor, Offset(right, top), Offset(right - corner, top), stroke, StrokeCap.Round)
            drawLine(reticleColor, Offset(right, top), Offset(right, top + corner), stroke, StrokeCap.Round)
            // Bottom-Left
            drawLine(reticleColor, Offset(left, bottom), Offset(left + corner, bottom), stroke, StrokeCap.Round)
            drawLine(reticleColor, Offset(left, bottom), Offset(left, bottom - corner), stroke, StrokeCap.Round)
            // Bottom-Right
            drawLine(reticleColor, Offset(right, bottom), Offset(right - corner, bottom), stroke, StrokeCap.Round)
            drawLine(reticleColor, Offset(right, bottom), Offset(right, bottom - corner), stroke, StrokeCap.Round)
        }

        // Front / Back Camera Lens Switcher
        IconButton(
            onClick = onToggleLens,
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(10.dp)
                .size(40.dp)
                .background(Color.Black.copy(alpha = 0.55f), CircleShape)
        ) {
            Icon(
                imageVector = Icons.Default.Cameraswitch,
                contentDescription = "Đổi camera trước/sau",
                tint = Color.White
            )
        }
    }
}
