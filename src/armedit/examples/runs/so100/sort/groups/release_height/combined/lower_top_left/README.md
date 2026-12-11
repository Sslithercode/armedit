Combined edit: placement/top_left (3 ops) + release_height/lower_release (1 op), applied together.
Not an edit-check'ed edit of its own: tested with `armedit run --task so100/sort --edit ...` on val_rollouts (60 episodes):
success 97% (base 98%), release_z 4.1 cm (base 8.4), red lands +1.2 cm left / +3.8 cm out (top_left alone: +2.9 / +3.3),
blue +3.6 / +3.0. The red-left shift is weaker at the lower carry height (re-probe needed for the full 3 cm).
