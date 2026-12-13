# active learning

labels are expensive. lab tests, experts, real robots, all cost money and time.
so instead of labeling random points and hoping, the model asks for the ones it's **least sure about**.
smart questions only.

## what it does

1D regression, simulated:

- makes a fake dataset
- starts with a few labeled points and a big pile of unlabeled ones
- fits a Gaussian process (it gives a guess *and* how unsure it is)
- picks the most unsure points to label next
- compares that with just picking random points
- plots the error over time and the final fits

spoiler: asking smart questions wins.

## files

```
main.py      # runs it + plots
dataset.py   # fake data, labeled pile vs unlabeled pile
model.py     # the GP (mean + std)
sampler.py   # "most unsure" picker + random picker
utils.py     # small helpers
```

## run

```bash
pip install numpy matplotlib scikit-learn
python main.py
```

play with it:
```bash
python main.py --iters 30 --init-labeled 6
python main.py --batch 3
python main.py --save outputs/al
```

## not perfect

- it's 1D so the plots look nice. real problems have way more dimensions
- if the data is noisy, it gets obsessed with outliers
- GPs get slow on big datasets

## maybe later

- 2D and more
- other models (random forests, deep ensembles)
- fancier ways to pick points (expected improvement, BALD)
- real data
