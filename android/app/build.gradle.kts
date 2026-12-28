// SPDX-License-Identifier: Apache-2.0
plugins { id("com.android.application") }

android {
    namespace = "fr.labtools.formulaire"
    compileSdk = 37
    defaultConfig {
        applicationId = "fr.labtools.formulaire"
        minSdk = 26
        targetSdk = 36
        versionCode = 20
        versionName = "0.10.0"
    }
    // The page is packaged as it stands in ../src: one copy, nothing to keep in step.
    sourceSets["main"].assets.directories.add(rootDir.parentFile.resolve("src").path)
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    lint { abortOnError = true }
}

base { archivesName = "formulaire-prepa-${android.defaultConfig.versionName}" }
