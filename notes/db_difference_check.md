# dB difference check: is the bright spring water plankton? (2026-12-05)

## Question

The models partly learn the season. In spring (weeks 1 to 17) the water is bright, about −65 to −80 dB, so much of it gets past the −70 dB school threshold. Could we remove it the way krill are removed in Echoview, by keeping only pixels whose 125 − 67 kHz difference is in the krill range (about +4 to +12 dB)?

## What we did

We looked at pixels above −70 dB at both frequencies, inside and outside DFO's boxes, in spring and later in the year. We averaged them into small cells (about 1 min by 1 m) before taking the difference, as is usual in Echoview. We didn't use the herring or salmon labels.

## What we found

The spring water sits near 0 dB, the same as fish, not in the krill range. 
15% spring water falls in the krill range BUT 25% of the krill fall in the schools. So a krill mask would remove more fish than water.

The −70 dB threshold removes almost all the water from July on, but about 1/4 of the spring water stays.

## Conclusion

The spring layer doesn't look like krill, so dB differencing can't separate it from the schools here. We don't use a krill mask.

## Figures

- `figures/db_difference_histograms.png`: the differences in spring and later, inside and outside the boxes
- `figures/db_difference_Week10_r22.png`: a typical spring school, showing which pixels were counted
- `figures/db_difference_Week8_r9.png`: a spring box where the inside looks like the outside
