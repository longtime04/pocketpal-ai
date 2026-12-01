package com.pocketpal.apikeepalive

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.provider.Settings
import android.util.Log
import androidx.core.content.ContextCompat
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.UiThreadUtil
import com.facebook.react.module.annotations.ReactModule
import com.pocketpal.specs.NativeApiKeepAliveSpec

@ReactModule(name = NativeApiKeepAliveSpec.NAME)
class ApiKeepAliveModule(reactContext: ReactApplicationContext) :
    NativeApiKeepAliveSpec(reactContext) {

    override fun start() {
        UiThreadUtil.runOnUiThread {
            try {
                ContextCompat.startForegroundService(
                    reactApplicationContext,
                    Intent(reactApplicationContext, ApiKeepAliveService::class.java),
                )
                requestBatteryExemption()
            } catch (e: Exception) {
                Log.w(TAG, "could not start keep-alive service", e)
            }
        }
    }

    override fun stop() {
        UiThreadUtil.runOnUiThread {
            reactApplicationContext.stopService(
                Intent(reactApplicationContext, ApiKeepAliveService::class.java),
            )
        }
    }

    /**
     * Doze and vendor battery managers can still throttle a foreground
     * service's process; ask once for the battery-optimisation exemption
     * when the user turns the server on (an activity is in front then).
     */
    private fun requestBatteryExemption() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.M) {
            return
        }
        val context = reactApplicationContext
        val power = context.getSystemService(PowerManager::class.java) ?: return
        if (power.isIgnoringBatteryOptimizations(context.packageName)) {
            return
        }
        val activity = context.currentActivity ?: return
        try {
            activity.startActivity(
                Intent(
                    Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,
                    Uri.parse("package:${context.packageName}"),
                ),
            )
        } catch (e: Exception) {
            Log.w(TAG, "battery exemption request refused", e)
        }
    }

    companion object {
        private const val TAG = "ApiKeepAliveModule"
    }
}
