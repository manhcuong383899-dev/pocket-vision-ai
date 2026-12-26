package com.pocketvision.ai.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

val BgDeep = Color(0xFF080D1A)
val BgSurface = Color(0xFF111827)
val BgCard = Color(0xFF192236)
val BgCardElevated = Color(0xFF222E47)

val AccentCyan = Color(0xFF38BDF8)
val AccentEmerald = Color(0xFF10B981)
val AccentViolet = Color(0xFFA78BFA)
val AccentAmber = Color(0xFFF59E0B)
val AccentRose = Color(0xFFF43F5E)

val TextPrimary = Color(0xFFF8FAFC)
val TextSecondary = Color(0xFF94A3B8)

private val PocketVisionDarkScheme = darkColorScheme(
    primary = AccentCyan,
    onPrimary = Color(0xFF041322),
    primaryContainer = Color(0xFF0C4A6E),
    onPrimaryContainer = Color(0xFFE0F2FE),
    secondary = AccentEmerald,
    onSecondary = Color(0xFF032015),
    secondaryContainer = Color(0xFF064E3B),
    onSecondaryContainer = Color(0xFFD1FAE5),
    tertiary = AccentViolet,
    background = BgDeep,
    onBackground = TextPrimary,
    surface = BgSurface,
    onSurface = TextPrimary,
    surfaceVariant = BgCard,
    onSurfaceVariant = TextSecondary,
    error = AccentRose
)

@Composable
fun PocketVisionTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = PocketVisionDarkScheme,
        content = content
    )
}
