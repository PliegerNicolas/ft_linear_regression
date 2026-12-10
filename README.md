# ft_linear_regression

Predicts the price *(in €)* of a car given its mileage *(in km)* using a [linear regression](https://en.wikipedia.org/wiki/Linear_regression) trained through [gradient descent](https://en.wikipedia.org/wiki/Gradient_descent).

All statistics are coded by hand and available in a small [statistics](srcs/linreg/statistics/) package.
External libraries are used for things such as drawing plots or parsing files.

The training data is found in [this file](./data/sources/km_price.csv).

## Usage

```sh
make
source .venv/bin/activate

train     -d data/sources/km_price.csv -m data/generated/model.json -p data/generated/cost.png
predict   -m data/generated/model.json -k 120000
plot      -d data/sources/km_price.csv -m data/generated/model.json -p data/generated/plot.png
precision -d data/sources/km_price.csv -m data/generated/model.json

deactivate
```

Datasets are provided as [CSV](https://en.wikipedia.org/wiki/Comma-separated_values) files.  
Models are saved as [JSON](https://en.wikipedia.org/wiki/JavaScript_Object_Notation) files.  
Plots are saved as [PNG](https://en.wikipedia.org/wiki/Portable_Network_Graphics) files.  

## Linear Regression

A [linear regression](https://en.wikipedia.org/wiki/Linear_regression) is a statistical model fitted to observed data, assuming the data follows a roughly linear tendency.  
Plotted on a graph, the model is a straight line passing as close as possible to all the data points at once.  
The points still scatter around that line, because the input alone never fully explains the output. Its predictions are therefore **estimates** of the **overall tendency**, not exact values.

<p align="center">
  <img
    src="assets/model/base.svg"
    alt="A straight line passing as close as possible to a cloud of points"
    width="360"
  ><br>
  <sub>The model sums up the overall tendency of the points as a single line</sub>
</p>

### Linear Function

The model is the [linear function](https://en.wikipedia.org/wiki/Linear_function) `f(x) = Ax + B`, where
- `x` is the **input** *(the mileage)*.
- `f(x)` is the **output** *(the estimated price)*.
- `A` is the **slope** *(the price change per km)*.
- `B` is the **intercept** *(the price at `0` km)*.

Its Python implementation is in [linearFunction.py](./srcs/linreg/common/linearFunction.py).

Training fits the model to the dataset by adjusting only the **slope** and the **intercept**.

### When It Works

A straight line only predicts well when the points follow one. Plotting the data first shows whether they do.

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

A linear regression is a choice, not a given. When the points follow a curve, another model can fit them better.

## Training

### Scoring a Line

Each pair of `A` and `B` draws a different line, so there are endless candidates. We want the one that fits the data best.

<p align="center">
  <img
    src="assets/model/possible_lines.svg"
    alt="Many candidate lines crossing the same observed data"
    width="360"
  >
</p>

An [**error**](srcs/linreg/statistics/error.py) is the difference between the line's estimate and a real price. It is positive when the line guesses too high and negative when it guesses too low.

<p align="center">
  <img
    src="assets/errors/error.svg"
    alt="A line through the points, with one error above the line and one below"
    width="360"
  ><br>
  <sub>Positive when the estimate is too high, negative when it is too low</sub>
</p>

Averaging all the errors of a line seems a natural way to score its accuracy.

This plain average, the *mean error*, fails because errors above and below the line cancel out. Any line through the average point *(average mileage, average price)* scores a perfect `0`, even a flat one ignoring the mileage entirely.

<p align="center">
  <img
    src="assets/errors/mean_error.svg"
    alt="A flat line at the average value, with errors above and below it that cancel out"
    width="360"
  ><br>
  <sub>A flat line at the average scores a perfect 0</sub>
</p>

The **Mean Absolute Error** *([MAE](srcs/linreg/statistics/meanAbsoluteError.py))* averages the absolute errors.  
Taking the absolute value removes the sign, and makes every error count in proportion to its size.

<p align="center">
  <img
    src="assets/errors/mean_absolute_error.svg"
    alt="A line through the points, with the size of each error drawn as a segment"
    width="360"
  ><br>
  <sub>Each error counts by its length</sub>
</p>

The **Mean Squared Error** *([MSE](srcs/linreg/statistics/meanSquaredError.py))* averages the squared errors.  
Squaring removes the sign, and makes large errors weigh much more than small ones.

<p align="center">
  <img
    src="assets/errors/mean_squared_error.svg"
    alt="A line through the points, with one square per point built on its error"
    width="360"
  ><br>
  <sub>Each error becomes a square, and the MSE is their average area</sub>
</p>

### Cost Function

The **cost function** `J(A, B)` maps each pair of `A` and `B` to the score of its line. Training searches it for the `A` and `B` with the lowest cost, its **minimum**.

The **gradient** of the cost is the direction in which the cost rises the fastest. It is zero at the minimum.

**MSE** and **MAE** are two viable cost functions. One is chosen based on two criteria:
- **Outliers**:
  - **MSE** squares a large error, so a few outliers can pull the line toward them.
  - **MAE** counts them in proportion to their size, so they sway it less.
- **Training**:
  - **MSE**'s gradient covers direction *(the errors' sign)* and distance *(the errors' size)*. The distance sizes each correction, so the corrections shrink as the line gets close and training settles.
  - **MAE**'s gradient covers only direction *(the errors' sign)*. The corrections don't shrink as the errors get smaller, so the line might keep bouncing around its best position.

Our [dataset](./data/sources/km_price.csv) has no extreme outliers, as can be validated after training by checking that the RMSE and MAE stay close *(see [Evaluation](#evaluation))*.  
We therefore chose to train with the **MSE**.

### Gradient Descent

Gradient descent starts from a flat line at `0`, with `A = 0` and `B = 0` *(`f(x) = 0x + 0`)*, and improves it step by step.

Here is a Python pseudo-code version of the gradient descent algorithm as presented in the subject, where `θ0` is the **intercept** *(`B`)* and `θ1` is the **slope** *(`A`)*:
```py
# estimatePrice(mileage) = θ0 + (θ1 ∗ mileage)
def estimatePrice(x):
    return (A * x) + B

#                        1    m-1
# tmpθ0 = learningRate ∗ ─ ∗  Σ  (estimatePrice(mileage[i]) − price[i])
#                        m    i=0
def interceptCorrection():
    m = len(mileage)
    errorSum = 0.0
    for i in range(m):
        error = estimatePrice(mileage[i]) - price[i]
        errorSum = errorSum + error
    return learningRate * (1 / m) * errorSum

#                        1    m-1
# tmpθ1 = learningRate ∗ ─ ∗  Σ  ((estimatePrice(mileage[i]) − price[i]) ∗ mileage[i])
#                        m    i=0
def slopeCorrection():
    m = len(mileage)
    mileageErrorSum = 0.0
    for i in range(m):
        error = estimatePrice(mileage[i]) - price[i]
        mileageErrorSum = mileageErrorSum + (error * mileage[i])
    return learningRate * (1 / m) * mileageErrorSum

# θ0 = θ0 − tmpθ0
# θ1 = θ1 − tmpθ1
for step in range(nbrOfSteps):
    tmpB = interceptCorrection()
    tmpA = slopeCorrection()
    B = B - tmpB
    A = A - tmpA
```

Both corrections must be computed from the same `A` and `B`, before either is updated:
- `interceptCorrection` averages the errors. It tells whether the whole line sits too high or too low, so subtracting it lowers or raises the **intercept**.
- `slopeCorrection` averages the errors weighted by their mileage. It tells whether the line should tilt, so subtracting it turns the **slope**. The further a car is from `0` km, the more its error counts.

Together, these two corrections point along the **gradient**. Each step moves the line against it, down the cost, which gives the method its name.  
The **learning rate** sets the size of each step. Too large, the line overshoots and the training diverges. Too small, it needs many more steps.  
Adjusting the learning rate dynamically, and rejecting any step that raises the cost, ensures the training never diverges. Our training does so: a step that lowers the cost is kept and grows the rate by 5%, any other step is dropped and halves it.

After the chosen number of steps, or once a step changes almost nothing *(a **convergence criterion**)*, `A` and `B` are saved.

### Normalizing the Mileage

The slope *(`A`)* multiplies the input like a lever, while the intercept *(`B`)* is only added. With large inputs, the slope's correction is amplified the same way, so no single learning rate suits both. Inputs far from `0` cause a second problem. Tilting the line also lifts it, so the intercept keeps undoing what the slope does.

Both problems disappear once the inputs are **normalized** before training, in two operations:
- Subtracting the average centers the inputs on `0`. A slope change now pivots the line in the middle of the data, leaving the line's overall height to the intercept alone.
- Dividing by the [standard deviation](srcs/linreg/statistics/pstdev.py), the typical gap between a value and the average, counts the inputs in standard deviations instead of kilometers, shrinking the lever.

The result is called the [z-score](srcs/linreg/statistics/zscore.py). It is the `mileage[i]` used by the corrections.

The output *(`f(x)`)* doesn't need normalizing, since rescaling it changes every correction alike.

Once trained, the slope and the intercept are converted back to the original unit:
- `slope = normalized slope / standard deviation of the input`
- `intercept = normalized intercept - (slope × average input)`

## Evaluation

Training finds the line with the lowest cost, which isn't necessarily a good one. A few indicators tell whether it can be trusted:
- [**RMSE**](srcs/linreg/statistics/rootMeanSquaredError.py), the typical error in the output's unit, to judge whether it is acceptable for its use.
- **Baseline RMSE**, the RMSE of a flat line always estimating the average real output, as the score any useful line must beat. It equals the outputs' [standard deviation](srcs/linreg/statistics/pstdev.py).
- **R²**, `1 - line's error / baseline's error`, the share of the baseline's error the line removes. It has no unit, so it compares lines across datasets. It is measured with the [MSE](srcs/linreg/statistics/rSquaredMse.py), the usual form, or with the [MAE](srcs/linreg/statistics/rSquaredMae.py), a non-standard variant of our own, less sensitive to outliers.
- **RMSE against [MAE](srcs/linreg/statistics/meanAbsoluteError.py)**. The RMSE is always at least the MAE, and the gap between them widens when a few outliers pull the line.

## Statistics Package

The tools behind training and evaluation, named after Python's [`statistics`](https://docs.python.org/3/library/statistics.html) module wherever a match exists.
Units are given relative to the data's own unit *(km or €)*.

| Tool | What it shows | Unit |
|---|---|---|
| [`fmean`](srcs/linreg/statistics/fmean.py) | The average value. | data |
| [`deviation`](srcs/linreg/statistics/deviation.py) | Gap from a value to the average. | data |
| [`pvariance`](srcs/linreg/statistics/pvariance.py) | Spread around the average, the baseline MSE. | data² |
| [`pstdev`](srcs/linreg/statistics/pstdev.py) | Typical gap to the average, the baseline RMSE. | data |
| [`meanAbsoluteDeviation`](srcs/linreg/statistics/meanAbsoluteDeviation.py) | Average distance to the average, the baseline MAE. | data |
| [`zscore`](srcs/linreg/statistics/zscore.py) | Gap to the average, counted in `pstdev`. | none |
| [`error`](srcs/linreg/statistics/error.py) | The estimate minus the real value. | data |
| [`meanSquaredError`](srcs/linreg/statistics/meanSquaredError.py) | The MSE, the cost lowered by training. | data² |
| [`rootMeanSquaredError`](srcs/linreg/statistics/rootMeanSquaredError.py) | The RMSE, the typical error. | data |
| [`meanAbsoluteError`](srcs/linreg/statistics/meanAbsoluteError.py) | The MAE, the robust error. | data |
| [`rSquaredMse`](srcs/linreg/statistics/rSquaredMse.py) | Share of the baseline's MSE the line removes. | none |
| [`rSquaredMae`](srcs/linreg/statistics/rSquaredMae.py) | Share of the baseline's MAE the line removes. | none |
