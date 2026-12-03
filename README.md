# ft_linear_regression

## Linear Regression

### Definition

A [Linear Regression](https://en.wikipedia.org/wiki/Linear_regression) is a statistical method that fits a linear model *([`f(x) = Ax + B`](#linear-function))* to observed data, assuming the relationship between input and output is roughly linear.

When the data is plotted on a graph, the model appears as a straight line passing as close as possible to all of the points at once.

The points still scatter around that line, because the input alone never explains everything about the output. Its predictions are therefore **estimates** of the **overall tendency**, not exact values.

<p align="center">
  <img
    src="assets/model/base.svg"
    alt="A straight line passing as close as possible to a cloud of points"
    width="240"
  ><br>
  <sub>The model sums up the overall tendency of the points as a single line</sub>
</p>

### Linear Function

[Linear Regression](#linear-regression) builds a **Linear Function**, so we must first understand what one is.

It is a first-degree function. Given a numeric input `x`, it returns an output following the formula `f(x) = Ax + B`, where:
- `x` is the **input**, the value given to the function.
- `f(x)` is the **output**, the value the function returns for `x`. It is always the same for a given `x`.
- `A` is the **slope**, how much the output changes when `x` increases by 1.
- `B` is the **intercept**, the output when `x = 0`. It is where the graph, a straight line, crosses the vertical axis.

Once chosen, the **slope** and **intercept** stay fixed, and only `x` varies:
```python
@dataclass(frozen=True, slots=True)
class LinearFunction:
    slope: float
    intercept: float

    def __call__(self, x: float) -> float:
        y = (self.slope * x) + self.intercept
        return y
```

### Target use-cases

A linear regression only predicts well when the points follow a straight line, and the closer they follow it, the more accurate the predictions.

Plotting the data on a graph first shows whether the points follow a straight line.

<table>
  <tr>
    <td align="center" width="33%">
      <img
        src="assets/scatter_plot/rent_size.svg"
        alt="Rent by apartment size"
        width="240"
      ><br>
      <sub>✅ Linear tendency</sub>
    </td>
    <td align="center" width="33%">
      <img
        src="assets/scatter_plot/speed_braking.svg"
        alt="Braking distance by speed"
        width="240"
      ><br>
      <sub>❌️ Curved tendency</sub>
    </td>
    <td align="center" width="33%">
      <img
        src="assets/scatter_plot/birth_month_grade.svg"
        alt="Exam grade by birth month"
        width="240"
      ><br>
      <sub>❌️ No tendency</sub>
    </td>
  </tr>
</table>

## Training & Estimation Methods

We must find the [Linear Function](#linear-function) that best fits the data.

Each pair of parameters draws a different line, so there are infinitely many candidates.

<p align="center">
  <img
    src="assets/model/possible_lines.svg"
    alt="Many candidate lines crossing the same observed data"
    width="240"
  >
</p>

The best one is the line that misses the data the least.

How the misses are counted is a choice, which gives two approaches:
- Squaring them, with the [MSE](#mean-squared-error-mse---the-cost), lets far-off points weigh heavily on the line.
- Taking their absolute value, with the [MAE](#mean-absolute-error-mae---the-robust-cost), keeps outliers from pulling the line.

Like any statistical model, it must be trained, meaning its parameters are adjusted until the line fits the observed data as closely as possible. Once trained, they stay fixed.

[Several estimation methods](https://en.wikipedia.org/wiki/Linear_regression#Estimation_methods) exist, each with its advantages and drawbacks. The two most common are:
1. **Gradient Descent** starts from any line and improves it step by step, until its cost, MSE or MAE, stops dropping.
   - ✅ Scales to large datasets and many input variables.
   - ❌️ Only approaches the exact result, and needs a well-chosen learning rate.
2. **Closed-form solution** *(Ordinary Least Squares)* computes the best parameters in one go.
   - ✅ Exact result, nothing to tune.
   - ❌️ Slow when the model has many input variables.
   - ❌️ Only exists for the MSE.

We will use **Gradient Descent**.

## Statistical Foundations

Every dataset holds information that statistics can measure and interpret.

I implemented my own [statistics](./srcs/linreg/statistics/) package, named after Python's standard [`statistics`](https://docs.python.org/3/library/statistics.html) module wherever a match exists.

### Toolbox

Every tool of the package at a glance. Only those worth reading on their own are explained in [Indicators](#indicators).

<table>
  <tr>
    <th>Tool</th>
    <th>What it shows</th>
    <th>Unit</th>
    <th>Built on</th>
  </tr>
  <tr>
    <th colspan="4"><i>Around the mean</i></th>
  </tr>
  <tr>
    <td><a href="srcs/linreg/statistics/fmean.py"><code>fmean</code></a></td>
    <td>The central value.</td>
    <td>unit</td>
    <td></td>
  </tr>
  <tr>
    <td><a href="srcs/linreg/statistics/deviation.py"><code>deviation</code></a></td>
    <td>Gap from a value to the mean.</td>
    <td>unit</td>
    <td></td>
  </tr>
  <tr>
    <td><a href="srcs/linreg/statistics/pvariance.py"><code>pvariance</code></a></td>
    <td>Spread around the mean.</td>
    <td>unit²</td>
    <td><code>deviation</code>, <code>fmean</code></td>
  </tr>
  <tr>
    <td><a href="srcs/linreg/statistics/pstdev.py"><code>pstdev</code></a></td>
    <td>Typical gap to the mean.</td>
    <td>unit</td>
    <td><code>pvariance</code></td>
  </tr>
  <tr>
    <td><a href="srcs/linreg/statistics/mean_absolute_deviation.py"><code>mean_absolute_deviation</code></a></td>
    <td>Average distance to the mean, where outliers weigh less.</td>
    <td>unit</td>
    <td><code>deviation</code>, <code>fmean</code></td>
  </tr>
  <tr>
    <td><a href="srcs/linreg/statistics/zscore.py"><code>zscore</code></a></td>
    <td>Gap to the mean counted in <code>pstdev</code>, used for <a href="#normalization---a-common-scale">normalization</a>.</td>
    <td>none</td>
    <td><code>deviation</code></td>
  </tr>
  <tr>
    <th colspan="4"><i>Around the line</i></th>
  </tr>
  <tr>
    <td><a href="srcs/linreg/statistics/residual.py"><code>residual</code></a></td>
    <td>Gap from a value to the line.</td>
    <td>unit</td>
    <td></td>
  </tr>
  <tr>
    <td><a href="srcs/linreg/statistics/mean_error.py"><code>mean_error</code></a></td>
    <td>Average gap to the line, showing if it guesses too high or too low.</td>
    <td>unit</td>
    <td><code>residual</code>, <code>fmean</code></td>
  </tr>
  <tr>
    <td><a href="srcs/linreg/statistics/mean_squared_error.py"><code>mean_squared_error</code></a></td>
    <td>Spread around the line, lowered by <a href="#steering-the-training">training</a>.</td>
    <td>unit²</td>
    <td><code>residual</code>, <code>fmean</code></td>
  </tr>
  <tr>
    <td><a href="srcs/linreg/statistics/root_mean_squared_error.py"><code>root_mean_squared_error</code></a></td>
    <td>Typical gap to the line.</td>
    <td>unit</td>
    <td><code>mean_squared_error</code></td>
  </tr>
  <tr>
    <td><a href="srcs/linreg/statistics/mean_absolute_error.py"><code>mean_absolute_error</code></a></td>
    <td>Average distance to the line, lowered by <a href="#steering-the-training">training</a> to resist outliers.</td>
    <td>unit</td>
    <td><code>residual</code>, <code>fmean</code></td>
  </tr>
  <tr>
    <td><a href="srcs/linreg/statistics/r_squared_mse.py"><code>r_squared_mse</code></a></td>
    <td>Share of the spread the line explains, from 0 to 1.</td>
    <td>none</td>
    <td><code>mean_squared_error</code>, <code>pvariance</code></td>
  </tr>
  <tr>
    <td><a href="srcs/linreg/statistics/r_squared_mae.py"><code>r_squared_mae</code></a></td>
    <td>Share of the distance the line explains, from 0 to 1, where outliers weigh less.</td>
    <td>none</td>
    <td><code>mean_absolute_error</code>, <code>mean_absolute_deviation</code></td>
  </tr>
</table>

## Indicators

These **indicator** tools are our focus. They tell us how well our line fits the dataset, each from its own angle.

<p align="center">∘ ∘ ∘ ∘ ∘</p>

### Mean Error *(ME)* - The bias

The average gap between each real value and its prediction.  
It measures the bias of our line.  

It shows whether the line overshoots or undershoots on average.  
Its value reads directly, in the unit of the real values. Positive means the line undershoots, negative that it overshoots.  
We aim for a bias of `0`.  

That alone doesn't make the line a good fit, since misses above and below can cancel out and hide errors.

<p align="center">
  <img
    src="assets/indicators/mean_error.svg"
    alt="A line running too low under the points, with dashed residuals from each point to it"
    width="360"
  ><br>
  <sub>The line runs too low, so the misses above outweigh those below</sub>
</p>

<p align="center">∘ ∘ ∘ ∘ ∘</p>

### Mean Squared Error *(MSE)* - The cost

The average of the squared gaps between each real value and its prediction.  
It scores how wrong our line is. This score is called the cost, a penalty the line pays for its misses during [training](#steering-the-training).  

Squaring makes every gap positive, so misses can no longer cancel out like with the [bias](#mean-error-me---the-bias), and makes each miss count with the square of its size, so large misses weigh much more.

Losing the sign means losing the side of the miss.  
Its unit being squared, the value means little on its own.  
It only serves to compare lines with each other. The lower the cost, the closer the line runs to the real values.  
We aim for a cost of `0`.

<p align="center">
  <img
    src="assets/indicators/mean_squared_error.svg"
    alt="A line through the points, with one square per point built on its residual"
    width="360"
  ><br>
  <sub>Each miss becomes a square, and the cost is their average area</sub>
</p>

<p align="center">∘ ∘ ∘ ∘ ∘</p>

### Root Mean Squared Error *(RMSE)* - The typical miss

The square root of the average of the squared gaps between each real value and its prediction.  
It measures the typical miss of our line.  

Taking the root brings the [cost](#mean-squared-error-mse---the-cost) back to the unit of the real values, while keeping its benefits.

Its value reads directly, as the typical distance between the line and a real value.  
We aim for a typical miss of `0`.

<p align="center">
  <img
    src="assets/indicators/root_mean_squared_error.svg"
    alt="A shaded band one RMSE above and below the line"
    width="360"
  ><br>
  <sub>Most points sit within one typical miss of the line</sub>
</p>

<p align="center">∘ ∘ ∘ ∘ ∘</p>

### Mean Absolute Error *(MAE)* - The robust cost

The average of the absolute gaps between each real value and its prediction.  
It scores how wrong our line is. This score is called the cost, a penalty the line pays for its misses during [training](#steering-the-training).  

Taking absolutes makes every gap positive, so misses can no longer cancel out like with the [bias](#mean-error-me---the-bias), and keeps each miss counting in proportion to its size, so a few outliers can't outweigh all the other points.

Losing the sign means losing the side of the miss.  
Its unit staying the one of the real values, the value reads directly as the average distance between the line and a real value.  
The lower the cost, the closer the line runs to the real values.  
We aim for a robust cost of `0`.

<p align="center">
  <img
    src="assets/indicators/mean_absolute_error.svg"
    alt="Points with one outlier far below, a red line fit on MAE through the bulk of the points and a dashed grey line fit on MSE tilted toward the outlier"
    width="360"
  ><br>
  <sub>The outlier drags the line fit on MSE toward it, while the line fit on MAE stays with the other points</sub>
</p>

<p align="center">∘ ∘ ∘ ∘ ∘</p>

### R² *(MSE)* - The share explained

The share of the spread of the real values that the line explains.  
It measures how much better our line does than the mean alone.  

It compares the [cost](#mean-squared-error-mse---the-cost) of our line to the cost of a flat line at the mean of the real values, which is their [`pvariance`](srcs/linreg/statistics/pvariance.py). That flat line is the simplest guess any useful line has to beat. It judges a line trained on this cost.

Its value reads directly, without unit, as a share. `1` means a perfect fit, `0` no better than the mean, and below `0` worse than it.  
We aim for an R² of `1`.

<p align="center">
  <img
    src="assets/indicators/r_squared_mse.svg"
    alt="A wide green band one pstdev around the mean line, overlaid with a narrow red band one RMSE around the line"
    width="360"
  ><br>
  <sub>The narrower the line's band compared to the mean's, the closer R² gets to 1</sub>
</p>

<p align="center">∘ ∘ ∘ ∘ ∘</p>

### R² *(MAE)* - The share explained, robustly

The share of the distance between the real values and their mean that the line explains.  
It measures how much better our line does than the mean alone, resisting outliers.  

It compares the [robust cost](#mean-absolute-error-mae---the-robust-cost) of our line to the robust cost of a flat line at the mean of the real values, which is their [`mean_absolute_deviation`](srcs/linreg/statistics/mean_absolute_deviation.py) *(MAD)*. That flat line is the simplest guess any useful line has to beat. It judges a line trained on this robust cost.

Its value reads directly, without unit, as a share. `1` means a perfect fit, `0` no better than the mean, and below `0` worse than it.  
We aim for an R² of `1`.

<p align="center">
  <img
    src="assets/indicators/r_squared_mae.svg"
    alt="A wide green band one MAD around the mean line, overlaid with a narrow red band one MAE around the line"
    width="360"
  ><br>
  <sub>The narrower the line's band compared to the mean's, the closer R² gets to 1</sub>
</p>

## Steering the Training

Whatever the [estimation method](#training--estimation-methods), training aims for the lowest cost, the [MSE](#mean-squared-error-mse---the-cost) or the [MAE](#mean-absolute-error-mae---the-robust-cost) depending on how outliers should weigh. How well it gets there depends on the data it is given, and on how its result is checked.

This can imply steps such as:
- [Cleaning](#cleaning---trustworthy-data), before training.
- [Normalization](#normalization---a-common-scale), before training.
- [Evaluation](#evaluation---did-it-work), after training.

### Cleaning - Trustworthy data
---

The line can only be as good as the points it learns from.  
Missing, invalid or duplicated rows are removed, and outliers are checked, since a single far-off point can pull the whole line toward it.

### Normalization - A common scale
---

Large values make the computations fragile, whatever the method.  
Rescaling the inputs and outputs between `0` and `1` before training keeps them stable.

The trained parameters are then converted back to the original units, so predictions still read in them.

### Evaluation - Did it work?
---

Once trained, the [indicators](#indicators) judge the line, whatever method produced it.

We aim for a bias close to `0`, a typical miss small next to the real values, and an R² close to `1`, using the R² that matches the cost the line was trained on.
