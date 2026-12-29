// SPDX-License-Identifier: Apache-2.0
package fr.labtools.formulaire

import android.annotation.SuppressLint
import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.Intent
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import android.os.CancellationSignal
import android.os.ParcelFileDescriptor
import android.print.PageRange
import android.print.PrintAttributes
import android.print.PrintDocumentAdapter
import android.print.PrintManager
import android.view.View
import android.view.WindowInsets
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.FrameLayout
import android.window.OnBackInvokedDispatcher
import java.io.ByteArrayInputStream
import java.io.IOException

private const val ORIGIN = "https://formulaire.invalid/"

/** One screen: the packaged page. It is served from the assets under a name that exists nowhere, and nothing else is ever loaded. */
open class MainActivity : Activity() {
    private lateinit var page: WebView
    private lateinit var frame: FrameLayout
    private var paper = Color.WHITE

    @SuppressLint("SetJavaScriptEnabled") // Only the packaged page runs, without any bridge to the native side.
    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        frame = FrameLayout(this)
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
        paintBars(resources.getBoolean(R.bool.dark))
        frame.setOnApplyWindowInsetsListener { view, insets ->
            if (Build.VERSION.SDK_INT >= 30) {
                val i = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout() or WindowInsets.Type.ime())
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
        override fun onReceivedTitle(view: WebView, title: String) { if ('|' in title) paintBars(title.endsWith("dark")) }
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
        getSystemService(PrintManager::class.java)?.print("Questions de cours", white, sheet)
    }

    private fun paintBars(dark: Boolean) {
        paper = Color.parseColor(if (dark) "#121614" else "#f4f0e5")
        frame.setBackgroundColor(paper); page.setBackgroundColor(paper)
        @Suppress("DEPRECATION")
        window.decorView.systemUiVisibility = if (dark) 0 else View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR or View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR
        if (Build.VERSION.SDK_INT < 35) @Suppress("DEPRECATION") { window.statusBarColor = paper; window.navigationBarColor = paper }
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
        val OTHERS = setOf("lab-in-pocket", "conduite-agentique", "fibre-simulators", "literature-search", "observatoire", "tikz-drawing-bank").map { "https://github.com/luyi-louis/$it" } // the list of the settings, OTHERS in app.js
        val SOURCES = listOf("https://doi.org/", "https://creativecommons.org/") // the pictures of the day: the publication, the licence
        val TYPES = mapOf("html" to "text/html", "js" to "text/javascript", "css" to "text/css", "woff2" to "font/woff2", "webp" to "image/webp")
    }
}
