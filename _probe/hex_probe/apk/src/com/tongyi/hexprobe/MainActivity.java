package com.tongyi.hexprobe;
import android.app.Activity;
import android.os.Bundle;
import android.util.Log;
public class MainActivity extends Activity {
    static { try { System.loadLibrary("rpcprobe"); } catch (Throwable t) { Log.e("HEXP", "load fail", t); } }
    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        Log.i("HEXP", "activity up (matrix ran in JNI_OnLoad)");
    }
}
