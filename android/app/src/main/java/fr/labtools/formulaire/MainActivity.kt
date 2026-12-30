// SPDX-License-Identifier: Apache-2.0
package fr.labtools.formulaire

import android.annotation.SuppressLint
import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.ContentValues
import android.content.Intent
import android.content.pm.ActivityInfo
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.Build
import android.os.Bundle
import android.os.CancellationSignal
import android.os.Environment
import android.os.ParcelFileDescriptor
import android.print.PageRange
import android.print.PrintAttributes
import android.print.PrintDocumentAdapter
import android.print.PrintManager
import android.provider.MediaStore
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.FrameLayout
import android.widget.Toast
import android.window.OnBackInvokedDispatcher
import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import kotlin.concurrent.thread

private const val ORIGIN = "https://formulaire.invalid/"

/** One screen: the packaged page. It is served from the assets under a name that exists nowhere, and nothing else is ever loaded. */
open class MainActivity : Activity() {
    private lateinit var page: WebView
    private lateinit var frame: FrameLayout
    private var paper = Color.WHITE
    private var foot = Color.WHITE // under the page: the colour of its tabs, --surface in app.css; paper is --bg
    private var shownWide: Boolean? = null
    private var shownFull = false

    @SuppressLint("SetJavaScriptEnabled") // Only the packaged page runs, without any bridge to the native side.
    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        frame = object : FrameLayout(this) {
            private val ink = Paint()
            override fun dispatchDraw(canvas: Canvas) { ink.color = foot; canvas.drawRect(0f, (height - paddingBottom).toFloat(), width.toFloat(), height.toFloat(), ink); super.dispatchDraw(canvas) }
        }
        page = WebView(this).apply {
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true // favourites, theme and text size
            settings.blockNetworkLoads = true
            settings.allowFileAccess = false
            settings.allowContentAccess = false
            settings.textZoom = (100 * resources.configuration.fontScale).toInt()
            webViewClient = PackagedPage()
            webChromeClient = Bars()
        }
        frame.addView(page)
        setContentView(frame)
        if (Build.VERSION.SDK_INT >= 29) window.isNavigationBarContrastEnforced = false // the three-button bar keeps the colour of the page
        alone(false, true) // the application opens on the picture of the day, alone on black; the first title of the page confirms it or brings the bars back
        paintBars(resources.getBoolean(R.bool.dark))
        frame.setOnApplyWindowInsetsListener { view, insets ->
            if (Build.VERSION.SDK_INT >= 30) {
                val i = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.ime() or if (shownFull) 0 else WindowInsets.Type.displayCutout())
                view.setPadding(i.left, i.top, i.right, i.bottom)
                WindowInsets.CONSUMED
            } else insets
        }
        if (Build.VERSION.SDK_INT >= 33) onBackInvokedDispatcher.registerOnBackInvokedCallback(OnBackInvokedDispatcher.PRIORITY_DEFAULT, ::goBack)
        prepare(page)
        if (state == null || page.restoreState(state) == null) page.loadUrl(ORIGIN + "index.html")
    }

    /** Called once, before the page is loaded. */
    protected open fun prepare(page: WebView) {}

    /** The page tells its theme through its title. */
    protected open inner class Bars : WebChromeClient() {
        override fun onReceivedTitle(view: WebView, title: String) { if ('|' in title) { val full = "|full|" in title; alone(if ("|wide|" in title) true else if (full || "|tall|" in title) false else null, full); paintBars(title.endsWith("dark")) } }
    }

    /** A picture alone on the screen: no bars, and the phone turned on its side for a wide one, whatever its lock says; full, around the camera too. Null: back to the page. */
    private fun alone(wide: Boolean?, full: Boolean) {
        if (full != shownFull) { shownFull = full; frame.requestApplyInsets() }
        if (wide == shownWide) return
        shownWide = wide
        requestedOrientation = if (wide == true) ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE else ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
        if (Build.VERSION.SDK_INT >= 30) window.insetsController?.run {
            systemBarsBehavior = WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            if (wide != null) hide(WindowInsets.Type.systemBars()) else show(WindowInsets.Type.systemBars())
        }
        if (Build.VERSION.SDK_INT >= 28) window.attributes = window.attributes.apply { layoutInDisplayCutoutMode = if (wide != null) WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES else WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_DEFAULT }
    }

    /** One of the packaged pictures, whole, into the phone's own (Pictures/Mordicus), in PNG so that every other application reads it. Before Android 10 that folder asks for a permission: the application's own folder instead. */
    private fun keep(name: String) {
        if (!PICTURE.matches(name)) return
        thread {
            val said = try { val picture = BitmapFactory.decodeStream(assets.open("content/pictures/$name.webp")) ?: throw IOException(name); keep(picture, "mordicus-${name.substringAfterLast('/')}.png") } catch (_: IOException) { null } catch (_: IllegalStateException) { null } catch (_: SecurityException) { null }
            runOnUiThread { Toast.makeText(this, if (said == null) getString(R.string.not_kept) else getString(R.string.kept, said), Toast.LENGTH_LONG).show() }
        }
    }

    private fun keep(picture: Bitmap, name: String): String {
        if (Build.VERSION.SDK_INT < 29) {
            val file = File(getExternalFilesDir(Environment.DIRECTORY_PICTURES) ?: throw IOException("no folder"), name)
            file.outputStream().use { if (!picture.compress(Bitmap.CompressFormat.PNG, 100, it)) throw IOException(name) }
            return file.path
        }
        val row = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, name); put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/Mordicus"); put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val at = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, row) ?: throw IOException("refused")
        try {
            contentResolver.openOutputStream(at).use { if (it == null || !picture.compress(Bitmap.CompressFormat.PNG, 100, it)) throw IOException(name) }
            contentResolver.update(at, ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }, null, null)
        } catch (e: IOException) { contentResolver.delete(at, null, null); throw e } // half a picture is not left behind
        return "Images/Mordicus"
    }

    override fun onSaveInstanceState(state: Bundle) { super.onSaveInstanceState(state); page.saveState(state) }

    override fun onDestroy() { frame.removeAllViews(); page.destroy(); super.onDestroy() }

    @SuppressLint("GestureBackNavigation") // from Android 13 on, the callback registered above takes over
    @Deprecated("Called up to Android 12 only")
    override fun onBackPressed() = goBack()

    private fun goBack() { if (page.canGoBack()) page.goBack() else finish() }

    /** The course questions on paper, or kept as a PDF: Android's own print screen, which needs no permission. */
    private fun print() {
        val sheet = PrintAttributes.Builder().setMediaSize(PrintAttributes.MediaSize.ISO_A4).build(); val shown = page.createPrintDocumentAdapter("questions-de-cours.pdf")
        // The view's own colour would fill the margins of the paper: white for as long as the print screen is open.
        val white = object : PrintDocumentAdapter() {
            override fun onStart() { page.setBackgroundColor(Color.WHITE); shown.onStart() }
            override fun onLayout(old: PrintAttributes?, new: PrintAttributes?, stop: CancellationSignal?, done: LayoutResultCallback?, extras: Bundle?) = shown.onLayout(old, new, stop, done, extras)
            override fun onWrite(pages: Array<out PageRange>?, to: ParcelFileDescriptor?, stop: CancellationSignal?, done: WriteResultCallback?) = shown.onWrite(pages, to, stop, done)
            override fun onFinish() { shown.onFinish(); page.setBackgroundColor(paper) }
        }
        getSystemService(PrintManager::class.java)?.print(getString(R.string.course), white, sheet)
    }

    private fun paintBars(dark: Boolean) {
        paper = if (shownWide != null) Color.BLACK else Color.parseColor(if (dark) "#121614" else "#f4f0e5") // a picture alone: black at once, never the page's colour first
        foot = if (shownWide != null) Color.BLACK else Color.parseColor(if (dark) "#1a1f1d" else "#fcf7ec")
        frame.setBackgroundColor(paper); page.setBackgroundColor(paper); frame.invalidate()
        @Suppress("DEPRECATION")
        window.decorView.systemUiVisibility = if (dark) 0 else View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR or View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR
        if (Build.VERSION.SDK_INT < 35) @Suppress("DEPRECATION") { window.statusBarColor = paper; window.navigationBarColor = foot }
    }

    private inner class PackagedPage : WebViewClient() {
        override fun shouldInterceptRequest(view: WebView, request: WebResourceRequest): WebResourceResponse {
            val url = request.url.toString().substringBefore('#').substringBefore('?')
            val type = TYPES[url.substringAfterLast('.')]
            if (request.method == "GET" && url.startsWith(ORIGIN) && type != null) try {
                return WebResourceResponse(type, "utf-8", assets.open(url.removePrefix(ORIGIN)))
            } catch (_: IOException) { /* not packaged: refused below */ }
            return WebResourceResponse("text/plain", "utf-8", 404, "Not packaged", emptyMap(), ByteArrayInputStream(ByteArray(0)))
        }

        // Nothing outside the package is loaded here. The project's own page, the two books, the author's other works and the publications the pictures come from, when touched, go to the phone's browser, which downloads the books.
        override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
            val url = request.url.toString()
            if (url == ORIGIN + "print") { if (request.hasGesture()) print(); return true }
            if (url.startsWith(ORIGIN + "save/")) { if (request.hasGesture()) keep(url.removePrefix(ORIGIN + "save/").removeSuffix(".png")); return true }
            if (url.startsWith(ORIGIN)) return false
            if ((url == PROJECT || url in BOOKS || url in OTHERS || SOURCES.any(url::startsWith)) && request.hasGesture()) try {
                startActivity(Intent(Intent.ACTION_VIEW, request.url))
            } catch (_: ActivityNotFoundException) { /* no browser on this phone */ }
            return true
        }
    }

    private companion object {
        const val PROJECT = "https://github.com/luyi-louis/mordicus"
        val BOOKS = setOf("Mordicus.pdf", "Confessions-d-un-taupin.pdf").map { "$PROJECT/releases/latest/download/$it" } // GitHub leads them to the latest version: every release carries both files under these names
        val OTHERS = setOf("lab-in-pocket", "conduite-agentique", "fibre-simulators", "literature-search", "observatoire", "art-in-pocket", "tikz-drawing-bank").map { "https://github.com/luyi-louis/$it" } // the list of the settings, OTHERS in app.js
        val SOURCES = listOf("https://doi.org/", "https://creativecommons.org/") // the pictures of the day: the publication, the licence
        val PICTURE = Regex("(grand/)?[a-z0-9-]{1,80}")
        val TYPES = mapOf("html" to "text/html", "js" to "text/javascript", "css" to "text/css", "woff2" to "font/woff2", "webp" to "image/webp")
    }
}
