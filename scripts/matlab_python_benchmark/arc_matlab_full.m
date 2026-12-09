function arc_matlab_full(directory, python, replicate, renderOnly)
% Native MATLAB I/O, normalization, cropping and graphics with shared N4 and ANTs engines.
    maxNumCompThreads(2);
    output = fullfile(directory, 'full_benchmark', 'matlab', sprintf('run_%d', replicate));
    if ~isfolder(output)
        mkdir(output);
    end
    if nargin >= 4 && renderOnly
        [normalized, lesion] = prepare_mni(output);
        plot_axes(normalized, lesion, fullfile(output, 'three_planes.png'));
        return;
    end
    engine = fullfile(directory, 'arc_preprocess_engine.py');
    templateDir = fullfile(fileparts(directory), 'mni152_2009a_sym');
    template = fullfile(templateDir, 'tpl-MNI152NLin2009aSym_res-1_T1w.nii.gz');
    brain = fullfile(templateDir, 'tpl-MNI152NLin2009aSym_res-1_desc-brain_mask.nii.gz');
    mrFile = fullfile(directory, 'T1w.nii');
    maskFile = fullfile(directory, 'lesion_in_T1.nii');
    timings = zeros(1, 6);
    timer = tic;
    image = niftiread(niftiinfo(mrFile));
    metadata = niftiinfo(maskFile);
    lesion = niftiread(metadata);
    timings(1) = toc(timer);
    timer = tic;
    [~, center, scale] = zscore_foreground(image);
    voxels = nnz(lesion);
    volume = voxels * prod(metadata.PixelDimensions(1:3)) / 1000;
    timings(2) = toc(timer);
    timer = tic;
    corrected = fullfile(output, 'T1_N4.nii');
    run_engine(python, engine, 'n4', mrFile, corrected);
    timings(3) = toc(timer);
    timer = tic;
    run_engine(python, engine, 'syn', corrected, maskFile, template, brain, output);
    timings(4) = toc(timer);
    fprintf('MATLAB run %d: SyN finished in %.1f s\n', replicate, timings(4));
    timer = tic;
    [normalized, lesion, cropOrigin] = prepare_mni(output);
    timings(5) = toc(timer);
    timer = tic;
    plot_axes(normalized, lesion, fullfile(output, 'three_planes.png'));
    timings(6) = toc(timer);
    row = struct('route', 'MATLAB', 'replicate', replicate, 'volume_native_ml', volume, ...
        'native_voxels', voxels, 'native_mean', center, 'native_sd', scale, ...
        'crop_shape_xyz', size(lesion), 'crop_voxels', nnz(lesion), ...
        'crop_start_xyz', cropOrigin, 'stage_seconds', timings);
    json = fopen(fullfile(output, 'timings.json'), 'w');
    assert(json ~= -1);
    cleaner = onCleanup(@() fclose(json)); %#ok<NASGU>
    fprintf(json, '%s\n', jsonencode(row, 'PrettyPrint', true));
end

function [normalized, lesion, cropOrigin] = prepare_mni(output)
    info = niftiinfo(fullfile(output, 'T1_MNI.nii'));
    image = niftiread(info);
    lesion = niftiread(fullfile(output, 'mask_MNI.nii'));
    assert(all(abs(info.PixelDimensions(1:3) - 1) < 1e-4), 'Expected a 1 mm MNI grid.');
    [xs, ys, zs] = foreground_bounds(image);
    normalized = zscore_foreground(image(xs, ys, zs));
    lesion = lesion(xs, ys, zs);
    assert(isequal(size(normalized), size(lesion)) && nnz(lesion) > 0);
    cropOrigin = [xs(1), ys(1), zs(1)] - 1;
end

function [output, center, scale] = zscore_foreground(input)
    output = double(input);
    mask = output > 0;
    values = output(mask);
    center = mean(values);
    scale = std(values, 1);
    output(mask) = (values - center) / scale;
end

function [xs, ys, zs] = foreground_bounds(input)
    foreground = input > 0;
    x = find(squeeze(any(foreground, [2, 3])));
    y = find(squeeze(any(foreground, [1, 3])));
    z = find(squeeze(any(foreground, [1, 2])));
    xs = x(1):x(end);
    ys = y(1):y(end);
    zs = z(1):z(end);
end

function run_engine(python, engine, stage, varargin)
    parts = string([{python, engine, stage}, varargin]);
    command = join('"' + parts + '"', ' ');
    [code, message] = system(command);
    assert(code == 0, 'Preprocessing engine failed: %s', message);
end

function plot_axes(image, lesion, path)
    page = figure('Visible', 'off', 'Position', [30, 30, 1050, 400], 'Color', [0.956, 0.969, 0.984]);
    cleaner = onCleanup(@() close(page)); %#ok<NASGU>
    layout = tiledlayout(page, 1, 3, 'Padding', 'compact');
    ink = [0.09, 0.15, 0.25];
    title(layout, 'MATLAB / Image Processing Toolbox  |  sub-M2012  |  MNI152', 'Color', ink);
    [~, axial] = max(squeeze(sum(lesion, [1, 2])));
    [~, coronal] = max(squeeze(sum(lesion, [1, 3])));
    [~, sagittal] = max(squeeze(sum(lesion, [2, 3])));
    views = {image(:, :, axial)', squeeze(image(:, coronal, :))', squeeze(image(sagittal, :, :))'};
    masks = {lesion(:, :, axial)', squeeze(lesion(:, coronal, :))', squeeze(lesion(sagittal, :, :))'};
    names = {'Aksiyal', 'Koronal', 'Sagital'};
    for index = 1:3
        ax = nexttile(layout);
        imshow(views{index}, [-2, 2], 'Parent', ax);
        set(ax, 'YDir', 'normal');
        hold(ax, 'on');
        contour(ax, masks{index}, [.5, .5], 'Color', [0.98, 0.67, 0.23], 'LineWidth', 1);
        title(ax, names{index}, 'Color', ink);
    end
    exportgraphics(page, path, 'Resolution', 130);
end
