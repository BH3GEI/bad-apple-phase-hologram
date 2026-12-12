#!/bin/zsh
# post.sh MASTER START_FRAME DUR OUT4K OUTTG OUT3x3 [HUD_PATCH.png]   (env AUDIO=path to the original song)
set -e
M=$1; SF=$2; DUR=$3; O4=$4; OT=$5; O9=$6; PATCH=${7:-}
if [ -n "$PATCH" ]; then ffmpeg -y -loglevel error -i $1 -i $PATCH -filter_complex overlay -c:v libx264 -preset medium -crf 10 -pix_fmt yuv444p ${TMPDIR:-/tmp}/holo_patched.mp4; M=${TMPDIR:-/tmp}/holo_patched.mp4; fi
AUD="${AUDIO:?set AUDIO to the original song file}"
SS=$(python3 -c "print($SF/30)")
J=$(ffmpeg -hide_banner -ss $SS -t $DUR -i "$AUD" -af loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json -f null - 2>&1 | sed -n '/^{/,/^}/p')
mi=$(echo $J | python3 -c "import json,sys;d=json.load(sys.stdin);print(f\"measured_I={d['input_i']}:measured_TP={d['input_tp']}:measured_LRA={d['input_lra']}:measured_thresh={d['input_thresh']}:offset={d['target_offset']}\")")
AF="loudnorm=I=-14:TP=-1.5:LRA=11:${mi}:linear=true,aresample=48000"
COL="-colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv"
VF="scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
ffmpeg -y -loglevel error -i $M -ss $SS -t $DUR -i "$AUD" -map 0:v -map 1:a -vf "$VF" -c:v libx264 -preset slow -bsf:v h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0 -b:v 20M -maxrate 25M -bufsize 40M ${=COL} -af "$AF" -c:a aac -b:a 320k -shortest -movflags +faststart $O4
ffmpeg -y -loglevel error -i $M -vf "scale=1920:1080:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p" -c:v libx264 -preset slow -b:v 8000k -pass 1 -passlogfile ${TMPDIR:-/tmp}/tgpass ${=COL} -an -f mp4 /dev/null
ffmpeg -y -loglevel error -i $M -ss $SS -t $DUR -i "$AUD" -map 0:v -map 1:a -vf "scale=1920:1080:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p" -c:v libx264 -preset slow -b:v 8000k -bsf:v h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0 -maxrate 9500k -bufsize 16M -pass 2 -passlogfile ${TMPDIR:-/tmp}/tgpass ${=COL} -af "$AF" -c:a aac -b:a 192k -shortest -movflags +faststart $OT
# 3x3 at 4K: 9 frames, includes occlusion hold
ffmpeg -y -loglevel error -i $M -vf "select='eq(n\,20)+eq(n\,70)+eq(n\,120)+eq(n\,165)+eq(n\,225)+eq(n\,285)+eq(n\,330)+eq(n\,380)+eq(n\,440)',scale=1280:720:flags=lanczos,tile=3x3" -frames:v 1 -q:v 2 $O9
ls -la $O4 $OT $O9
ffmpeg -hide_banner -i $O4 -af ebur128 -f null - 2>&1 | grep -A2 'Integrated' | head -3
