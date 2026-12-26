package com.pocketvision.ai.ui.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.pocketvision.ai.ml.EpochMetrics
import com.pocketvision.ai.ui.theme.AccentAmber
import com.pocketvision.ai.ui.theme.AccentCyan
import com.pocketvision.ai.ui.theme.AccentEmerald
import com.pocketvision.ai.ui.theme.BgCard
import com.pocketvision.ai.ui.theme.TextSecondary
import kotlin.math.max

/**
 * Dual-curve Canvas chart displaying live epoch-by-epoch Cross-Entropy Loss & Validation Accuracy.
 */
@Composable
fun TrainingCurvesChart(
    history: List<EpochMetrics>,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .background(BgCard)
            .padding(14.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "Đồ thị Hội tụ Mạng Nơ-ron",
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.Bold
            )
            Row(verticalAlignment = Alignment.CenterVertically) {
                LegendDot(color = AccentAmber, label = "Loss")
                Spacer(modifier = Modifier.width(10.dp))
                LegendDot(color = AccentCyan, label = "Train Acc")
                Spacer(modifier = Modifier.width(10.dp))
                LegendDot(color = AccentEmerald, label = "Val Acc")
            }
        }

        Spacer(modifier = Modifier.height(12.dp))

        if (history.isEmpty()) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(150.dp),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = "Bấm 'Huấn luyện AI' để xem quá trình giảm Loss theo thời gian thực",
                    style = MaterialTheme.typography.bodySmall,
                    color = TextSecondary
                )
            }
        } else {
            Canvas(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(160.dp)
            ) {
                val w = size.width
                val h = size.height
                val padV = 10.dp.toPx()
                val usableH = h - padV * 2

                // Subtle horizontal grid lines
                val gridColor = Color.White.copy(alpha = 0.08f)
                for (g in 0..4) {
                    val y = padV + usableH * (g / 4f)
                    drawLine(gridColor, Offset(0f, y), Offset(w, y), strokeWidth = 1.dp.toPx())
                }

                val maxLoss = max(0.5f, history.maxOf { it.trainLoss } * 1.05f)
                val count = history.size

                fun xAt(index: Int): Float =
                    if (count <= 1) w / 2f else (index.toFloat() / (count - 1).toFloat()) * w

                val lossPath = Path()
                val trainAccPath = Path()
                val valAccPath = Path()

                history.forEachIndexed { i, m ->
                    val x = xAt(i)
                    val yLoss = padV + usableH * (1f - (m.trainLoss / maxLoss).coerceIn(0f, 1f))
                    val yTrainAcc = padV + usableH * (1f - m.trainAccuracy.coerceIn(0f, 1f))
                    val yValAcc = padV + usableH * (1f - m.valAccuracy.coerceIn(0f, 1f))

                    if (i == 0) {
                        lossPath.moveTo(x, yLoss)
                        trainAccPath.moveTo(x, yTrainAcc)
                        valAccPath.moveTo(x, yValAcc)
                    } else {
                        lossPath.lineTo(x, yLoss)
                        trainAccPath.lineTo(x, yTrainAcc)
                        valAccPath.lineTo(x, yValAcc)
                    }
                }

                val strokeStyle = Stroke(
                    width = 2.6.dp.toPx(),
                    cap = StrokeCap.Round,
                    join = StrokeJoin.Round
                )
                drawPath(lossPath, AccentAmber, style = strokeStyle)
                drawPath(trainAccPath, AccentCyan.copy(alpha = 0.8f), style = strokeStyle)
                drawPath(valAccPath, AccentEmerald, style = strokeStyle)
            }

            val last = history.last()
            Spacer(modifier = Modifier.height(8.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(
                    text = "Epoch ${last.epoch}/${last.totalEpochs}",
                    style = MaterialTheme.typography.labelMedium,
                    color = TextSecondary
                )
                Text(
                    text = "Loss: ${"%.4f".format(last.trainLoss)}",
                    style = MaterialTheme.typography.labelMedium,
                    color = AccentAmber,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    text = "Val Acc: ${(last.valAccuracy * 100).toInt()}%",
                    style = MaterialTheme.typography.labelMedium,
                    color = AccentEmerald,
                    fontWeight = FontWeight.Bold
                )
            }
        }
    }
}

@Composable
private fun LegendDot(color: Color, label: String) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(
            modifier = Modifier
                .size(8.dp)
                .background(color, CircleShape)
        )
        Spacer(modifier = Modifier.width(4.dp))
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall,
            color = TextSecondary
        )
    }
}
