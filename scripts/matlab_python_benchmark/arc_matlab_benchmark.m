function arc_matlab_benchmark(directory)
% Time the same three operations as benchmark_python.py, after two warmups.
    maxNumCompThreads(1);
    paths = {fullfile(directory, 'T1w.nii'), fullfile(directory, 'lesion_in_T1.nii')};
    timings = zeros(9, 3);
    for iteration = -1:9
        clock = tic;
        [image, mask, spacing] = read_pair(paths);
        ioTime = toc(clock);
        clock = tic;
        [normalized, center, scale] = normalize_image(image);
        normTime = toc(clock);
        clock = tic;
        voxels = nnz(mask > 0);
        volume = voxels * prod(spacing) / 1000;
        volumeTime = toc(clock);
        if iteration > 0
            timings(iteration, :) = [ioTime, normTime, volumeTime] * 1000;
        end
        clear image mask
        if iteration < 9
            clear normalized
        end
    end
    assert(isfinite(volume) && volume > 0);
    result = struct('version', version, 'reader', 'niftiread', 'timings_ms', timings, ...
                    'shape', size(normalized), 'voxel_count', voxels, 'volume_ml', volume, ...
                    'intensity_mean', center, 'intensity_sd', scale);
    json = fopen(fullfile(directory, 'matlab_measurements.json'), 'w');
    assert(json ~= -1);
    cleaner = onCleanup(@() fclose(json));
    fprintf(json, '%s\n', jsonencode(result, 'PrettyPrint', true));
    clear cleaner
    save(fullfile(directory, 'matlab_normalized.mat'), 'normalized', '-v7', '-nocompression');
    disp(result);
end

function [image, mask, spacing] = read_pair(paths)
    imageInfo = niftiinfo(paths{1});
    maskInfo = niftiinfo(paths{2});
    image = niftiread(imageInfo);
    mask = niftiread(maskInfo);
    assert(strcmpi(maskInfo.SpaceUnits, 'Millimeter'));
    spacing = maskInfo.PixelDimensions(1:3);
    assert(isequal(size(image), size(mask)));
end

function [result, center, scale] = normalize_image(raw)
    image = double(raw);
    region = image > 0;
    values = image(region);
    center = mean(values);
    scale = std(values, 1);
    result = image;
    result(region) = (values - center) / scale;
end
