#!/bin/bash
exec /usr/local/cuda/bin/compute-sanitizer --tool memcheck --target-processes all \
  --log-file /tmp/xing4-sanitizer.log \
  /data/xing4/bin/strata-0.1.82-xing4-sm75-tc-moemmq-pf4 "$@"
