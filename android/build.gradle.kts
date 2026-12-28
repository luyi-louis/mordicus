// SPDX-License-Identifier: Apache-2.0
buildscript {
    repositories { google(); mavenCentral() }
    dependencies { classpath("org.jetbrains.kotlin:kotlin-gradle-plugin:2.4.20") } // the Kotlin built into the Android plugin follows this version
}
plugins { id("com.android.application") version "9.4.0" apply false }
