# CS-FDTR Hardware Random-Sampling Reference

This directory documents the MATLAB hardware-side random-sampling logic used to implement compressive-sensing FDTR acquisition. The code is provided as a **hardware integration reference** for the experimental scanning program; it is separate from the Python Stage-1 fitting and Stage-2 compressed-sensing reconstruction code.

## File

```text
hardware/CS_FDTR_hardware_sampling_core_excerpt.m
```

The MATLAB file reorganizes the supplied GUIDE code excerpt into four parts:

1. `edit298_Callback` validates the sampling-rate input.
2. `pushbutton158_Callback` loads a previously used `random_sampling_matrix` from a MAT file.
3. `csfdtr_create_incremental_sampling` generates new random, non-overlapping sampling positions.
4. `csfdtr_sparse_serpentine_scan` scans the grid in a serpentine path and moves the stage only when the current pixel belongs to the newly generated sampling list.

The acquisition-specific FDTR commands after the stage motion are intentionally left as an integration point because they depend on the complete experimental program, lock-in settings, waiting time, signal storage, and other hardware configuration that are not included in the supplied code excerpt.

## Sampling-rate convention

The MATLAB core follows the supplied expression

```matlab
number_of_new_points = round(total_point * sampling_rate);
```

Therefore, `sampling_rate` is the fraction of the **full grid added in the current acquisition**, not the cumulative target fraction after a previous sampling list has been loaded.

For the 15%/25% incremental workflow in this repository:

```text
First acquisition:
    no previous sampling file loaded
    edit298 = 0.15
    -> approximately 15% new pixels

Second acquisition:
    load the first 15% random_sampling_matrix
    edit298 = 0.10
    -> approximately 10% additional non-overlapping pixels
    -> approximately 25% cumulative sampling
```

With this implementation, loading a 15% sampling list and then entering `0.25` would request another 25% of the full image, rather than a cumulative 25% target.

## Incremental random sampling

The essential hardware-side operation is equivalent to:

```matlab
available_indices = setdiff(1:total_point, previous_sampling_indices);
new_sampling_indices = randsample( ...
    available_indices, ...
    round(total_point * sampling_rate), ...
    false);
```

This guarantees that the newly selected pixels do not overlap the previously loaded sampling positions. The reference file also returns

```matlab
cumulative_sampling_matrix
```

which is the union of the previous and newly generated indices and can be saved for the next incremental acquisition.

A typical save operation after acquisition is:

```matlab
random_sampling_matrix = cumulative_sampling_matrix;
save('HUST_interface_sampling.mat', 'random_sampling_matrix');
```

The exact MAT-file naming and the other recorded FDTR variables should follow the main acquisition program.

## Serpentine scanning

The supplied hardware code reverses the fast-axis direction on alternating rows:

```text
row 1:  left -> right
row 2:  right -> left
row 3:  left -> right
...
```

This avoids a large return motion after every scan row. A pixel is acquired only when

```matlab
ismember(num_cols * (i - 1) + j, random_sampling_matrix)
```

is true. The hardware then moves to the selected coordinate with

```matlab
Controller.MOV('1', x(i,j));
Controller.MOV('2', y(i,j));
```

The index convention above is the convention used by the supplied acquisition code and should be kept consistent when generating, saving, or reloading hardware sampling lists.

## Hardware/software dependencies

The supplied excerpt refers to components from the experimental control environment rather than dependencies of the Python analysis package. In particular, the complete MATLAB acquisition program must provide:

- MATLAB GUIDE handles, including `handles.edit298`;
- `num_rows`, `num_cols`, and scan-coordinate arrays `x` and `y`;
- a stage/piezo controller object providing `Controller.MOV`;
- the Zurich Instruments LabOne MATLAB interface providing `ziDAQ`;
- `poll_time` and `poll_timeout`;
- MATLAB `randsample` for random sampling without replacement;
- the FDTR acquisition and data-saving commands executed after each selected stage movement.

## Relation to the Python workflow

The hardware sampling list controls **where the experiment acquires data**. The Python Stage 1 subsequently determines measured positions from the actual finite, nonzero `R`/`Phi` signals in the MAT file rather than relying on `random_sampling_matrix` as the validity mask. This keeps data processing tied to signals that were actually recorded.

The intended workflow is:

```text
MATLAB hardware acquisition
    -> random sparse pixel selection
    -> stage motion and FDTR signal acquisition
    -> save R, Phi, Frequencies, coordinates, and sampling metadata

Python Stage 1
    -> pointwise FDTR fitting
    -> sparse G_after_layer_2 and k_iso_layer_3 maps

Python Stage 2
    -> compressed-sensing reconstruction of G_after_layer_2
```

## Small organizational changes relative to the supplied excerpt

To make the excerpt easier to archive and reuse, the reference file makes only a few explicit organizational/robustness changes around the supplied logic:

- the previously loaded sampling list is normalized to a numeric row vector before `setdiff`;
- the sampling-rate helper checks that the value lies between 0 and 1;
- loading a MAT file checks that `random_sampling_matrix` exists;
- `cumulative_sampling_matrix` is returned explicitly as a convenience for incremental acquisition;
- the instrument-specific acquisition body after `Controller.MOV` is left as a marked placeholder because that part was not present in the supplied excerpt.

The random-selection rule, exclusion of previously sampled indices, serpentine row direction, custom row-wise point index `num_cols * (i - 1) + j`, `ziDAQ` calls, and `Controller.MOV` stage commands follow the supplied hardware code.

## Important integration note

`CS_FDTR_hardware_sampling_core_excerpt.m` is a reference extraction of the supplied hardware-side logic, not a complete replacement for the original experimental GUI/acquisition application. The complete acquisition sequence, instrument initialization, stage-settling logic, lock-in configuration, error handling, and signal saving remain experiment-specific and must stay in the laboratory control program.
