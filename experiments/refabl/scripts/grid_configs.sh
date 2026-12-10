GRID=""; for l in $(seq 8 28); do for a in 1.0 1.5 2.0; do GRID="$GRID L$(printf %02d $l)_a$a"; done; done
