#!/bin/bash
# Runs Yuval's two distillation tests, then the comparison.
# Run from the distillation/ folder.
#
#   bash run_all.sh            # full data (use a GPU node)
#   bash run_all.sh --sample   # quick test on the small sample
#
# TEST A: a much larger teacher on the SAME inputs as the student (cnn_same)
# TEST B: a large teacher on RICHER inputs, incl. the full 12x12 EM2 (cnn_rich)
set -e
EXTRA="$1"

# Step 1: the two teachers
python train_teacher.py --model cnn_same $EXTRA
python train_teacher.py --model cnn_rich $EXTRA

# Step 2: the small MLP student, 3 seeds each:
#   no teacher (baseline), learning from teacher A, learning from teacher B
for seed in 42 123 456; do
  python train_student.py --alpha 0 --init-seed $seed $EXTRA
  for teacher in cnn_same cnn_rich; do
    python train_student.py --alpha 0.5 --teacher $teacher --init-seed $seed $EXTRA
  done
done

# Step 3: table and plot
python compare.py
