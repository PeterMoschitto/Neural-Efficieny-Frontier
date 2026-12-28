# Transformer choice repeat timing

The synthesis run timed each of seven transformer rows once and chose `int8 of head prune 1 + ffn prune 30% + recover 800`. Its lead over the float version of the same net was 0.2% on NumPy and 2.0% on PyTorch. This note asks whether that lead survives repetition.

The specification is [docs/specs/transformer-choice-repeat.md](../specs/transformer-choice-repeat.md). The measured note is [docs/report/transformer-choice-repeat.md](../report/transformer-choice-repeat.md).

## Why one timing is weak evidence

A CPU does not run at one fixed speed. Clock frequency, cache state, and other processes move every timing on the machine together. In this run the PyTorch throughput of the float combined row ranged from 12344 to 12923 examples per second across rounds, a spread of about 4.7%. A single comparison of two rows can be smaller than that drift.

Order can also bias a comparison. If one row always runs right after another, any effect of the preceding work lands on the same row every time.

## Balanced order

A Williams design is a Latin square with one extra property. Each row takes each position in a round equally often, and each ordered pair of rows is adjacent equally often. For seven rows that takes 14 rounds. The run also alternates whether NumPy or PyTorch is timed first.

## Paired differences

Within one round the machine is in roughly the same state for every row. Dividing one row's throughput by another's in the same round cancels most of the shared drift. The median of those 14 ratios is the reported difference.

The interval comes from a bootstrap. The 14 ratios are resampled with replacement 10,000 times, the median of each resample is taken, and the middle 95% of those medians is the interval. When the whole interval lies above zero, the first row is distinguishably faster.

## What the run showed

The combined head-and-FFN prune, in either its float or INT8 form, was the fastest row in all 14 rounds on both runtimes. The leader was 2.12% ahead of `ffn prune 30% + recover` on NumPy and 15.16% ahead on PyTorch. The same prune therefore buys much more speed under PyTorch than under NumPy.

Dequant INT8 expands its weights back to float before timing, so the INT8 and float versions run the same shapes. Their paired difference was +0.06% on NumPy and -0.07% on PyTorch. The NumPy interval contains zero. The PyTorch interval, -0.23% to -0.02%, lies just below zero, so the pinned rule counts the float row as faster there. A gap that small, with opposite signs on the two runtimes, is not a practical speed advantage for either version.

The PyTorch medians of those two rows look 1.2% apart, 12601.8 against 12457.6. That gap comes from the rounds splitting into a faster and a slower machine state. The paired difference of 0.07% is the fairer comparison.

## What this does not say

The rounds were taken in one process on one machine. They measure timing noise there. They do not show how the ranking would change on other hardware, at another batch size, or with another training seed. The intervals are not adjusted for the number of comparisons, and the leader was chosen from the same rounds used to test it.
