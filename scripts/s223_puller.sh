#!/bin/bash
# local: pull each seed's packed tar the moment it lands (md5-verified), emit a line per event. exits when all 3 pulled.
P=$1; T=${TMPDIR:-/tmp}; got() { [ -e runs/pod_logs/s223_$1/.pulled ] || [ -e runs/pod_logs/s223_$1/.fatal ]; }
while true; do
  while read S IP PORT ID; do
    got $S && continue
    st=$(ssh -n -i ~/.ssh/runpod -o ConnectTimeout=20 -p $PORT root@$IP 'cat /workspace/tells/s223.status 2>/dev/null; true' 2>/dev/null) || { echo "UNREACHABLE $S $ID"; continue; }
    if echo "$st" | grep -q FATAL; then echo "FATAL $S $ID"; mkdir -p runs/pod_logs/s223_$S; touch runs/pod_logs/s223_$S/.fatal; continue; fi
    if echo "$st" | grep -q PACKED; then
      rm=$(ssh -n -i ~/.ssh/runpod -p $PORT root@$IP "md5sum /workspace/s223_$S.tar" | cut -d' ' -f1)
      scp -q -i ~/.ssh/runpod -P $PORT root@$IP:/workspace/s223_$S.tar $T/s223_$S.tar
      lo=$(md5 -q $T/s223_$S.tar)
      if [ "$rm" = "$lo" ]; then
        tar xf $T/s223_$S.tar -C . && mkdir -p runs/pod_logs/s223_$S && mv s223_*.log s223.status runs/pod_logs/s223_$S/ 2>/dev/null
        echo "PULLED $S $ID md5=$lo status=$(echo $st | tr '\n' ' ')"; touch runs/pod_logs/s223_$S/.pulled
      else echo "MD5_MISMATCH $S $ID"; fi
    fi
  done < $P
  [ $(ls runs/pod_logs/s223_*/.pulled runs/pod_logs/s223_*/.fatal 2>/dev/null | wc -l) -ge 3 ] && { echo ALL_DONE; exit 0; }
  sleep 120
done
