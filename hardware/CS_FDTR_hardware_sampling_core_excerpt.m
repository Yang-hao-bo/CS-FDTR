function edit298_Callback(hObject, eventdata, handles)
%EDIT298_CALLBACK Validate the sampling-rate entry in the MATLAB GUIDE GUI.
%
% The value entered in edit298 is interpreted by the sampling core as the
% fraction of the FULL scan grid to acquire in the current acquisition step.
% Example: enter 0.15 for an initial 15% acquisition. If a previous 15%
% sampling list is loaded and the target is 25% cumulative sampling, enter
% 0.10 to acquire an additional non-overlapping 10%.

value = str2double(get(hObject, 'String'));

if isnan(value)
    set(hObject, 'String', 0);
    errordlg('Input must be a number', 'Error');
    return
end

guidata(hObject, handles)
end


function edit298_CreateFcn(hObject, eventdata, handles)
%EDIT298_CREATEFCN Set the standard GUIDE edit-box background on Windows.

if ispc && isequal(get(hObject, 'BackgroundColor'), ...
        get(0, 'defaultUicontrolBackgroundColor'))
    set(hObject, 'BackgroundColor', 'white');
end
end


function pushbutton158_Callback(hObject, eventdata, handles)
%PUSHBUTTON158_CALLBACK Load a previously used sampling-index list.
%
% The selected MAT file is expected to contain:
%     random_sampling_matrix
%
% Despite its historical name, the supplied acquisition code uses this
% variable as a vector/list of integer scan indices.

clc
handles.random_sampling_matrix = [];

[file, path] = uigetfile('*.mat', 'Select the MAT file');

if isequal(file, 0) || isequal(path, 0)
    disp('User pressed cancel')
else
    disp(['User selected ', fullfile(path, file)])
    data = load(fullfile(path, file));

    if ~isfield(data, 'random_sampling_matrix')
        errordlg('The selected MAT file does not contain random_sampling_matrix.', ...
            'Missing variable');
        return
    end

    handles.random_sampling_matrix = data.random_sampling_matrix;
    guidata(hObject, handles);
end
end


function [random_sampling_matrix, cumulative_sampling_matrix] = ...
    csfdtr_create_incremental_sampling(handles, num_rows, num_cols)
%CSFDTR_CREATE_INCREMENTAL_SAMPLING Create non-overlapping random samples.
%
% Inputs
% ------
% handles   : GUIDE handles structure containing edit298 and optionally a
%             previously loaded random_sampling_matrix.
% num_rows  : number of rows in the scan grid.
% num_cols  : number of columns in the scan grid.
%
% Outputs
% -------
% random_sampling_matrix
%     Integer index list acquired in THIS sampling step.
% cumulative_sampling_matrix
%     Union of previously loaded indices and the newly selected indices.
%
% This follows the supplied CS-FDTR hardware logic:
%     number of NEW points = round(total_point * sampling_rate)
% and excludes all previously loaded positions from the new random draw.

% Create random sampling indices to control the acquisition process.
total_point = num_rows * num_cols;
sampling_rate = str2double(get(handles.edit298, 'String'));

if isnan(sampling_rate) || sampling_rate < 0 || sampling_rate > 1
    error('Sampling rate must be a number between 0 and 1.');
end

if isfield(handles, 'random_sampling_matrix') && ...
        ~isempty(handles.random_sampling_matrix)
    random_sampling_matrix_b = handles.random_sampling_matrix;
else
    random_sampling_matrix_b = [];
end

% Normalize the previous sampling list to a numeric row vector.
random_sampling_matrix_b = double(random_sampling_matrix_b(:).');
random_sampling_matrix_b = unique(random_sampling_matrix_b);

all_indices = 1:total_point;
available_indices = setdiff(all_indices, random_sampling_matrix_b);
number_of_new_points = round(total_point * sampling_rate);

if number_of_new_points > numel(available_indices)
    error(['Requested %d new points, but only %d unmeasured points remain. ' ...
        'Reduce the sampling rate.'], ...
        number_of_new_points, numel(available_indices));
end

random_sampling_matrix = randsample( ...
    available_indices, number_of_new_points, false);
random_sampling_matrix = random_sampling_matrix(:).';

cumulative_sampling_matrix = unique([ ...
    random_sampling_matrix_b, random_sampling_matrix]);
end


function csfdtr_sparse_serpentine_scan( ...
    random_sampling_matrix, num_rows, num_cols, x, y, ...
    Controller, poll_time, poll_timeout)
%CSFDTR_SPARSE_SERPENTINE_SCAN Move only to selected random sampling points.
%
% This function preserves the supplied serpentine scan logic. Odd-numbered
% rows run left-to-right and even-numbered rows run right-to-left to avoid
% unnecessary long stage movements between neighboring scan rows.
%
% Required external objects/functions are part of the experimental setup:
%     Controller.MOV(...)  - piezo/stage motion controller
%     ziDAQ(...)           - Zurich Instruments LabOne MATLAB API
%
% Insert the experiment-specific FDTR acquisition commands at the marked
% location after the stage reaches each selected (x, y) position.

for i = 1:num_rows
    tic
    ziDAQ('sync');  % Flush the data queue.
    data = ziDAQ('poll', poll_time, poll_timeout); %#ok<NASGU>

    if mod(i, 2)
        % Odd rows: left to right.
        a = 1;
        b = 1;
        c = num_cols;
    else
        % Even rows: right to left.
        a = num_cols;
        b = -1;
        c = 1;
    end

    for j = a:b:c
        % The original hardware code uses this custom row-wise index.
        point_index = num_cols * (i - 1) + j;

        if ismember(point_index, random_sampling_matrix)
            Controller.MOV('1', x(i, j));
            Controller.MOV('2', y(i, j));

            % ---------------------------------------------------------
            % Insert the experiment-specific FDTR measurement sequence
            % here, including settling, lock-in acquisition, and saving
            % R/Phi signals for the selected pixel.
            % ---------------------------------------------------------
        end
    end

    toc
end
end
