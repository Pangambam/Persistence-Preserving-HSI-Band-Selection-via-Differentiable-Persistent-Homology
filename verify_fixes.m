%% VERIFY_FIXES
%  Targeted verification of the two surgical upgrades:
%    1. Edge-preserving 2D 80%-trimmed 4-neighbor H0 noise energy (u_noise_2d)
%    2. SNR-gated Stage 2 candidate pool
%  Evaluates Pavia University & Indian Pines (5-seed RBF-SVM + Ablation + Stress Test).

clear; clc; close all;
rng(2026);

datasets_cfg = {
    'Indian Pines',     fullfile('datasets', 'Indian Pines', 'Indian_pines.mat'),  'indian_pines_corrected', fullfile('datasets', 'Indian Pines', 'Indian_pines_gt.mat'),  'indian_pines_gt',  0.10, 34;
    'Pavia University', fullfile('datasets', 'Pavia', 'PaviaU.mat'),               'paviaU',                 fullfile('datasets', 'Pavia', 'PaviaU_gt.mat'),               'paviaU_gt',        0.05, 32;
};

seeds_5 = [2026, 2027, 2028, 2029, 2030];
seeds_3 = [2026, 2027, 2028];
box_c = 50;
k_main = 15;

fprintf('========================================================================================\n');
fprintf(' Verification 1: Component Ablation on Indian Pines & Pavia University (k=%d, 5-Seed SVM)\n', k_main);
fprintf('========================================================================================\n');

ablation_names = {'1. H0-Raw', '2. +ScaleNorm', '3. +IntraH0 (2D)', '4. +AdaptiveH1', '5. +Stage2Swap (Full)'};

for d_i = 1:2
    d_name = datasets_cfg{d_i, 1};
    S1 = load(datasets_cfg{d_i, 2}, datasets_cfg{d_i, 3});
    S2 = load(datasets_cfg{d_i, 4}, datasets_cfg{d_i, 5});
    cube = double(S1.(datasets_cfg{d_i, 3}));
    gt   = double(S2.(datasets_cfg{d_i, 5}));
    cube = (cube - min(cube(:))) / max(max(cube(:)) - min(cube(:)), 1e-12);
    [H, W, B] = size(cube);
    tr_ratio = datasets_cfg{d_i, 6};
    n_land   = datasets_cfg{d_i, 7};

    [X_clean, ~, X_half1, X_half2, u_noise_2d] = extract_spatial_landmarks(cube, gt > 0, n_land, 0.25);
    X_all_mat = reshape(cube, H * W, B);
    mg = max(2, floor(B / (3 * k_main)));

    base_o = struct('lambda1', 1.0, 'lambda_intra', 0.0, 'lambda_sp', 0.20, 'max_iter', 30, ...
        'lr', 0.85, 'compute_h1', false, 'adaptive_h1', false, 'scale_normalize', false, ...
        'use_stage2', false, 'min_gap', mg, 'refine_swaps', 1, ...
        'X_half1', X_half1, 'X_half2', X_half2, 'u_noise', u_noise_2d, 'verbose', false);

    cfg_list = cell(1, 5);
    cfg_list{1} = base_o;
    cfg_list{2} = setfield(base_o, 'scale_normalize', true);
    cfg_list{3} = setfield(cfg_list{2}, 'lambda_intra', 0.25);
    cfg_list{4} = setfield(setfield(cfg_list{3}, 'compute_h1', true), 'adaptive_h1', true);
    cfg_list{5} = setfield(cfg_list{4}, 'use_stage2', true);

    [~, ~, hist_ref] = pphbs_select(X_clean, k_main, setfield(cfg_list{5}, 'max_iter', 1));

    fprintf('\n>>> %s:\n', d_name);
    fprintf('    %-24s | %7s | %7s | %-15s | %-15s | Selected Bands\n', 'Variant', 'W2(H0)', 'W2(H1)', 'SVM OA (%)', 'SVM AA (%)');
    fprintf('    ---------------------------------------------------------------------------------------------------------\n');
    for v_i = 1:5
        [S_v, ~, ~] = pphbs_select(X_clean, k_main, cfg_list{v_i});
        topo_v = evaluate_band_subset_topology(X_clean, S_v, hist_ref.ref, Inf, true);
        svm_v  = eval_svm_hsi(X_all_mat, gt(:), S_v, tr_ratio, seeds_5, box_c);
        fprintf('    %-24s | %7.4f | %7.4f | %6.2f +- %4.2f | %6.2f +- %4.2f | [%s]\n', ...
            ablation_names{v_i}, topo_v.w2_h0, topo_v.w2_h1, ...
            svm_v.oa_mean, svm_v.oa_std, svm_v.aa_mean, svm_v.aa_std, num2str(S_v));
    end
end

fprintf('\n========================================================================================\n');
fprintf(' Verification 2: Mixed Noise-Band Stress Test (Gaussian + Impulse + Stripe, 3-Seed SVM)\n');
fprintf('========================================================================================\n');

corrupt_fracs = [0.10, 0.20];
stress_methods = {'PP-HBS (Fixed)', 'E-FDPC', 'ASPS', 'OCF', 'WaLuMI'};

for d_i = 1:2
    d_name = datasets_cfg{d_i, 1};
    S1 = load(datasets_cfg{d_i, 2}, datasets_cfg{d_i, 3});
    S2 = load(datasets_cfg{d_i, 4}, datasets_cfg{d_i, 5});
    cube_orig = double(S1.(datasets_cfg{d_i, 3}));
    gt        = double(S2.(datasets_cfg{d_i, 5}));
    cube_orig = (cube_orig - min(cube_orig(:))) / max(max(cube_orig(:)) - min(cube_orig(:)), 1e-12);
    [H, W, B] = size(cube_orig);
    tr_ratio = datasets_cfg{d_i, 6};
    n_land   = datasets_cfg{d_i, 7};
    mg = max(2, floor(B / (3 * k_main)));

    fprintf('\n>>> Stress Test on %s:\n', d_name);
    for f_i = 1:numel(corrupt_fracs)
        frac = corrupt_fracs(f_i);
        [cube_c, bad_bands] = inject_mixed_band_noise(cube_orig, frac, 99 + 10 * d_i + f_i);
        [Xc_c, ~, Xh1_c, Xh2_c, un_c] = extract_spatial_landmarks(cube_c, gt > 0, n_land, 0.25);

        X_all_c = reshape(cube_c, H * W, B);
        fg_idx = find(gt(:) > 0);
        rng(300 + d_i);
        sub_fg = fg_idx(randperm(numel(fg_idx), min(5000, numel(fg_idx))));
        X_samp_c = X_all_c(sub_fg, :);

        opts_c = struct('lambda1', 1.0, 'lambda_intra', 0.25, 'lambda_sp', 0.20, 'max_iter', 30, ...
            'lr', 0.85, 'compute_h1', true, 'adaptive_h1', true, 'scale_normalize', true, ...
            'use_stage2', true, 'min_gap', mg, 'refine_swaps', 1, ...
            'X_half1', Xh1_c, 'X_half2', Xh2_c, 'u_noise', un_c, 'verbose', false);
        [S_pphbs_c, ~, ~] = pphbs_select(Xc_c, k_main, opts_c);

        fprintf('  Corruption %.0f%% (%d bad bands):\n', frac * 100, numel(bad_bands));
        for mi = 1:numel(stress_methods)
            if mi == 1
                S_cur = S_pphbs_c;
            else
                S_cur = sota_hbs_baselines(stress_methods{mi}, X_samp_c, k_main, cube_c);
            end
            n_bad = sum(ismember(S_cur, bad_bands));
            clean_pct = 100.0 * (1.0 - n_bad / numel(S_cur));
            svm_c = eval_svm_hsi(X_all_c, gt(:), S_cur, tr_ratio, seeds_3, box_c);
            fprintf('    %-15s | Clean Bands: %5.1f%% (%2d/%2d) | SVM OA: %6.2f +- %4.2f%%\n', ...
                stress_methods{mi}, clean_pct, k_main - n_bad, k_main, svm_c.oa_mean, svm_c.oa_std);
        end
    end
end

function [cube_out, bad_bands] = inject_mixed_band_noise(cube_in, frac, seed)
    cube_out = cube_in;
    if frac <= 0, bad_bands = []; return; end
    [H, W, B] = size(cube_in);
    rng(seed);
    n_bad = max(1, round(frac * B));
    bad_bands = sort(randperm(B, n_bad));
    for i = 1:n_bad
        b = bad_bands(i);
        mode_id = mod(i - 1, 3);
        if mode_id == 0
            cube_out(:, :, b) = min(1.0, max(0.0, cube_out(:, :, b) + 0.25 * randn(H, W)));
        elseif mode_id == 1
            band_img = cube_out(:, :, b);
            mask_sp = rand(H, W) < 0.25;
            salt = rand(H, W) > 0.5;
            band_img(mask_sp & salt) = 1.0;
            band_img(mask_sp & ~salt) = 0.0;
            cube_out(:, :, b) = band_img;
        else
            band_img = cube_out(:, :, b);
            bad_cols = rand(1, W) < 0.20;
            band_img(:, bad_cols) = repmat(rand(1, nnz(bad_cols)), H, 1);
            cube_out(:, :, b) = band_img;
        end
    end
end
