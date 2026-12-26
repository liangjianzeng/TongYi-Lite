#!/system/bin/sh
D=/data/local/tmp/hex_line_1226
cd $D
export LD_LIBRARY_PATH=$D
export ADSP_LIBRARY_PATH="$D;$D/vendor_rfsa;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
exec ./hex_probe1 "$@"
