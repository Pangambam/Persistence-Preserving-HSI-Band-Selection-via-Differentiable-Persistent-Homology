%% EXPORT_SPRINGER_ARTIFACTS
%  Computes exact dataset statistics, 5-seed per-class accuracies (Indian Pines
%  & PaviaU), convergence / persistence-diagram history, classification maps,
%  and high-resolution vector PDF figures for the Springer Nature full paper.

clear; clc; close all;
load('journal_suite_results.mat');
load('round2_revision_results.mat');
out_dir = fullfile(pwd, 'springer_manuscript');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

datasets_cfg = {
    'Indian Pines',     fullfile('datasets', 'Indian Pines', 'Indian_pines.mat'),  'indian_pines_corrected', fullfile('datasets', 'Indian Pines', 'Indian_pines_gt.mat'),  'indian_pines_gt',  0.10;
    'Salinas',          fullfile('datasets', 'Salinas', 'Salinas.mat'),            'salinas_corrected',      fullfile('datasets', 'Salinas', 'Salinas_gt.mat'),            'salinas_gt',       0.05;
    'Pavia University', fullfile('datasets', 'Pavia', 'PaviaU.mat'),               'paviaU',                 fullfile('datasets', 'Pavia', 'PaviaU_gt.mat'),               'paviaU_gt',        0.05;
    'Pavia Centre',     fullfile('datasets', 'Pavia Centre', 'Pavia.mat'),         'pavia',                  fullfile('datasets', 'Pavia Centre', 'Pavia_gt.mat'),         'pavia_gt',         0.02;
};

fprintf('=== DATASET SPECIFICATIONS ===\n');
for d = 1:4
    S1 = load(datasets_cfg{d, 2}, datasets_cfg{d, 3});
    S2 = load(datasets_cfg{d, 4}, datasets_cfg{d, 5});
    cube = double(S1.(datasets_cfg{d, 3}));
    gt   = double(S2.(datasets_cfg{d, 5}));
    clear S1 S2;
    [H, W, B] = size(cube);
    cube = (cube - min(cube(:))) / max(max(cube(:)) - min(cube(:)), 1e-12);
    nz_px = nnz(any(abs(cube) > 1e-12, 3));
    lbl_px = nnz(gt > 0);
    n_cls = numel(unique(gt(gt > 0)));
    fprintf('%-16s | %4d x %4d x %3d | Classes=%2d | Labeled=%6d | NonZero=%6d (%.1f%%) | Train=%.0f%%\n', ...
        datasets_cfg{d, 1}, H, W, B, n_cls, lbl_px, nz_px, 100*nz_px/(H*W), datasets_cfg{d, 6}*100);
    clear cube gt;
end

%% 1. Extract PP-HBS Mechanism History & Convergence on Indian Pines & PaviaU
S1 = load(datasets_cfg{1, 2}, datasets_cfg{1, 3});
cube_ip = double(S1.(datasets_cfg{1, 3}));
cube_ip = (cube_ip - min(cube_ip(:))) / max(max(cube_ip(:)) - min(cube_ip(:)), 1e-12);
clear S1;
[Xc_ip, ~, Xh1_ip, Xh2_ip, un_ip] = extract_spatial_landmarks(cube_ip, [], 34, 0.05, true);
opts_ip = struct('lambda1', 1.0, 'lambda_intra', 0.08, 'lambda_sp', 0.20, 'max_iter', 30, ...
    'lr', 0.85, 'compute_h1', true, 'adaptive_h1', true, 'scale_normalize', true, ...
    'use_stage2', true, 'min_gap', max(2, floor(200/45)), 'refine_swaps', 1, ...
    'X_half1', Xh1_ip, 'X_half2', Xh2_ip, 'u_noise', un_ip, 'verbose', false);
[S_ip, w_ip, hist_ip] = pphbs_select(Xc_ip, 15, opts_ip);

S1 = load(datasets_cfg{3, 2}, datasets_cfg{3, 3});
cube_pu = double(S1.(datasets_cfg{3, 3}));
cube_pu = (cube_pu - min(cube_pu(:))) / max(max(cube_pu(:)) - min(cube_pu(:)), 1e-12);
clear S1;
[Xc_pu, ~, Xh1_pu, Xh2_pu, un_pu] = extract_spatial_landmarks(cube_pu, [], 34, 0.05, true);
opts_pu = struct('lambda1', 1.0, 'lambda_intra', 0.08, 'lambda_sp', 0.20, 'max_iter', 30, ...
    'lr', 0.85, 'compute_h1', true, 'adaptive_h1', true, 'scale_normalize', true, ...
    'use_stage2', true, 'min_gap', max(2, floor(103/45)), 'refine_swaps', 1, ...
    'X_half1', Xh1_pu, 'X_half2', Xh2_pu, 'u_noise', un_pu, 'verbose', false);
[S_pu, w_pu, hist_pu] = pphbs_select(Xc_pu, 15, opts_pu);
clear cube_pu;

% SNR profile for IP panel
bv_ip = hist_ip.ref.band_v;
snr_ip = bv_ip ./ (un_ip + 1e-6 * mean(bv_ip));
bad_ip = find(snr_ip < 0.11 * median(snr_ip));
fprintf('\nIP masked low-SNR bands (<0.11*med): [%s]\n', num2str(bad_ip'));

%% Figure 1: Mechanism, Convergence & Persistence Alignment (2 x 2)
f_mech = figure('Visible', 'off', 'Units', 'inches', 'Position', [1, 1, 7.2, 4.9]);
tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% (a) Learned weights & clean/noise mask on Indian Pines
ax1 = nexttile; hold(ax1, 'on');
bar(ax1, 1:200, w_ip, 'FaceColor', [0.00, 0.38, 0.78], 'EdgeColor', 'none');
stem(ax1, S_ip, w_ip(S_ip) + 0.004, 'r', 'Marker', 'o', 'MarkerSize', 4.5, 'LineWidth', 1.1);
for bi = 1:numel(bad_ip)
    xline(ax1, bad_ip(bi), '--k', 'Alpha', 0.35);
end
xlabel(ax1, 'Spectral Band Index (b)', 'FontSize', 8);
ylabel(ax1, 'Learned Weight w_b^*', 'FontSize', 8);
title(ax1, '(a) Indian Pines Simplex Weights (Dashed = Masked)', 'FontSize', 8.5, 'FontWeight', 'bold');
xlim(ax1, [1 200]); set(ax1, 'FontSize', 7.5); grid(ax1, 'on'); box(ax1, 'on');

% (b) Entropic Mirror Descent Convergence & Top-k Weight Concentration
ax2 = nexttile; hold(ax2, 'on');
it = 1:numel(hist_ip.loss);
yyaxis(ax2, 'left');
plot(ax2, it, hist_ip.w2_h0, '-o', 'Color', [0.00, 0.38, 0.78], 'LineWidth', 1.4, 'MarkerSize', 3.5);
plot(ax2, it, hist_pu.w2_h0, '--s', 'Color', [0.85, 0.33, 0.10], 'LineWidth', 1.4, 'MarkerSize', 3.5);
plot(ax2, it, hist_ip.w2_h1, '-.^', 'Color', [0.15, 0.60, 0.25], 'LineWidth', 1.2, 'MarkerSize', 3.5);
ylabel(ax2, 'Wasserstein Distortion W_2', 'FontSize', 8);
ylim(ax2, [0, 0.18]);
yyaxis(ax2, 'right');
plot(ax2, it, (1 - hist_ip.gini) * 200, ':d', 'Color', [0.49, 0.18, 0.56], 'LineWidth', 1.4, 'MarkerSize', 3.5);
ylabel(ax2, 'Eff. Weight Norm B||w||_2^2', 'FontSize', 8);
xlabel(ax2, 'Mirror Descent Iteration (t)', 'FontSize', 8);
title(ax2, '(b) Stage 1 Convergence & Concentration', 'FontSize', 8.5, 'FontWeight', 'bold');
legend(ax2, {'IP W_2(H_0)', 'PaviaU W_2(H_0)', 'IP W_2(H_1)', 'IP B||w||_2^2'}, 'FontSize', 6.8, 'Location', 'northwest');
set(ax2, 'FontSize', 7.5); grid(ax2, 'on'); box(ax2, 'on');

% (c) Persistence Diagram Alignment (Indian Pines H0 & H1)
ax3 = nexttile; hold(ax3, 'on');
d0r = hist_ip.ref.dgm0_ref; d1r = hist_ip.ref.dgm1_ref;
d0s = hist_ip.final_metrics.dgm0; d1s = hist_ip.final_metrics.dgm1;
mx_d = max([d0r(:); d0s(:); d1r(:); d1s(:)]) * 1.05;
plot(ax3, [0 mx_d], [0 mx_d], 'k-', 'LineWidth', 0.9);
plot(ax3, d0r(:,1), d0r(:,2), 'o', 'Color', [0.00, 0.38, 0.78], 'MarkerSize', 5, 'LineWidth', 1.1);
plot(ax3, d0s(:,1), d0s(:,2), '+', 'Color', [0.85, 0.15, 0.45], 'MarkerSize', 5.5, 'LineWidth', 1.2);
if ~isempty(d1r)
    plot(ax3, d1r(:,1), d1r(:,2), 's', 'Color', [0.15, 0.60, 0.25], 'MarkerSize', 4.5, 'LineWidth', 1.0);
end
if ~isempty(d1s)
    plot(ax3, d1s(:,1), d1s(:,2), 'x', 'Color', [0.93, 0.55, 0.05], 'MarkerSize', 5, 'LineWidth', 1.1);
end
xlabel(ax3, 'Birth Filtration Scale (\epsilon_b)', 'FontSize', 8);
ylabel(ax3, 'Death Filtration Scale (\epsilon_d)', 'FontSize', 8);
title(ax3, '(c) Indian Pines Persistence Preservation', 'FontSize', 8.5, 'FontWeight', 'bold');
legend(ax3, {'Diagonal', 'Ref H_0', 'PP-HBS H_0', 'Ref H_1', 'PP-HBS H_1'}, 'FontSize', 6.8, 'Location', 'southeast');
xlim(ax3, [0 mx_d]); ylim(ax3, [0 mx_d]); set(ax3, 'FontSize', 7.5); grid(ax3, 'on'); box(ax3, 'on');

% (d) 4-Dataset OA Bar Summary (Top methods)
ax4 = nexttile; hold(ax4, 'on');
show_m = [1, 2, 3, 4, 5, 7, 8, 11]; % Full, PP-HBS, IVFS, OCF, WaLuMI, E-FDPC, OPBS, Uniform
show_lbl = {part1(1).results(show_m).method};
oa_mat = zeros(4, numel(show_m));
for d = 1:4
    for j = 1:numel(show_m)
        oa_mat(d, j) = part1(d).results(show_m(j)).svm.oa_mean;
    end
end
b_plt = bar(ax4, oa_mat);
b_cols = [0.25 0.25 0.25; 0.00 0.38 0.78; 0.85 0.15 0.45; 0.85 0.33 0.10; 0.93 0.69 0.13; 0.15 0.60 0.25; 0.30 0.75 0.93; 0.55 0.55 0.55];
for j = 1:numel(show_m), b_plt(j).FaceColor = b_cols(j, :); end
set(ax4, 'XTick', 1:4, 'XTickLabel', {'Indian Pines', 'Salinas', 'PaviaU', 'Pavia Centre'}, 'FontSize', 7.2);
ylabel(ax4, '5-Seed RBF-SVM OA (%)', 'FontSize', 8);
title(ax4, '(d) Cross-Dataset Classification Comparison', 'FontSize', 8.5, 'FontWeight', 'bold');
legend(ax4, show_lbl, 'FontSize', 6.3, 'NumColumns', 4, 'Location', 'southoutside');
ylim(ax4, [50 102]); grid(ax4, 'on'); box(ax4, 'on');

exportgraphics(f_mech, fullfile(out_dir, 'fig_sn_mechanism.pdf'), 'ContentType', 'vector');
close(f_mech);

%% 2. 5-Seed Per-Class Accuracy on Indian Pines & PaviaU + IP Classification Maps
pc_methods_idx = [1, 2, 3, 4, 5, 7, 8, 11]; % Full, PP-HBS, IVFS, OCF, WaLuMI, E-FDPC, OPBS, Uniform
pc_names = {part1(1).results(pc_methods_idx).method};
seeds_5 = [2026, 2027, 2028, 2029, 2030];

for d_sub = [1, 3]
    S1 = load(datasets_cfg{d_sub, 2}, datasets_cfg{d_sub, 3});
    S2 = load(datasets_cfg{d_sub, 4}, datasets_cfg{d_sub, 5});
    cube = double(S1.(datasets_cfg{d_sub, 3}));
    gt   = double(S2.(datasets_cfg{d_sub, 5}));
    clear S1 S2;
    [H, W, B] = size(cube);
    cube = (cube - min(cube(:))) / max(max(cube(:)) - min(cube(:)), 1e-12);
    X_all = reshape(cube, H*W, B);
    classes = unique(gt(gt > 0));
    nc = numel(classes);

    fprintf('\n=== PER-CLASS 5-SEED RBF-SVM ACCURACY (%s, k=15) ===\n', datasets_cfg{d_sub, 1});
    hdr = sprintf('%-6s | ', 'Class');
    for j = 1:numel(pc_names), hdr = [hdr, sprintf('%-10s | ', pc_names{j})]; end %#ok<AGROW>
    fprintf('%s\n', hdr);

    pc_acc_all = zeros(nc, numel(pc_names));
    maps_pred = cell(1, numel(pc_names));

    for j = 1:numel(pc_names)
        S_cur = part1(d_sub).results(pc_methods_idx(j)).bands;
        X_sub = X_all(:, S_cur);
        cls_seeds = zeros(nc, numel(seeds_5));
        t_svm = templateSVM('KernelFunction', 'rbf', 'Standardize', true, 'KernelScale', 'auto', 'BoxConstraint', 50);
        for s_i = 1:numel(seeds_5)
            rng(seeds_5(s_i));
            tr_idx = []; te_idx = [];
            for c_i = 1:nc
                idx_c = find(gt(:) == classes(c_i));
                perm = idx_c(randperm(numel(idx_c)));
                n_tr = max(3, round(datasets_cfg{d_sub, 6} * numel(perm)));
                tr_idx = [tr_idx; perm(1:n_tr)]; %#ok<AGROW>
                te_idx = [te_idx; perm((n_tr+1):end)]; %#ok<AGROW>
            end
            mdl = fitcecoc(X_sub(tr_idx, :), gt(tr_idx), 'Learners', t_svm, 'Coding', 'onevsone', 'Verbose', 0);
            yp = predict(mdl, X_sub(te_idx, :));
            yt = gt(te_idx);
            for c_i = 1:nc
                mk = (yt == classes(c_i));
                cls_seeds(c_i, s_i) = 100.0 * sum(yp(mk) == classes(c_i)) / max(sum(mk), 1);
            end
            if d_sub == 1 && s_i == 1
                fg_all = find(gt(:) > 0);
                pred_fg = predict(mdl, X_sub(fg_all, :));
                pmap = zeros(H, W);
                pmap(fg_all) = pred_fg;
                pmap(tr_idx) = gt(tr_idx);
                maps_pred{j} = pmap;
            end
        end
        pc_acc_all(:, j) = mean(cls_seeds, 2);
    end

    for c_i = 1:nc
        line = sprintf('C%-5d | ', classes(c_i));
        for j = 1:numel(pc_names)
            line = [line, sprintf('%10.2f | ', pc_acc_all(c_i, j))]; %#ok<AGROW>
        end
        fprintf('%s\n', line);
    end

    if d_sub == 1
        % Export Classification Map figure for Indian Pines
        f_map = figure('Visible', 'off', 'Units', 'inches', 'Position', [1, 1, 7.2, 3.8]);
        tiledlayout(2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
        cmap = [0 0 0; parula(16)];
        % Ground truth
        ax = nexttile; imagesc(ax, gt); axis(ax, 'image', 'off');
        colormap(ax, cmap); caxis(ax, [0 16]);
        title(ax, 'Ground Truth', 'FontSize', 8.5, 'FontWeight', 'bold');
        % First 7 selectors
        map_pick = [1, 2, 3, 5, 6, 7, 8];
        for k_m = 1:numel(map_pick)
            ji = map_pick(k_m);
            ax = nexttile; imagesc(ax, maps_pred{ji}); axis(ax, 'image', 'off');
            colormap(ax, cmap); caxis(ax, [0 16]);
            oa_lbl = part1(1).results(pc_methods_idx(ji)).svm.oa_mean;
            title(ax, sprintf('%s (%.2f%%)', pc_names{ji}, oa_lbl), 'FontSize', 8, 'FontWeight', 'bold');
        end
        exportgraphics(f_map, fullfile(out_dir, 'fig_sn_maps.pdf'), 'ContentType', 'vector');
        close(f_map);
    end
    clear cube gt X_all;
end

%% 3. Export Springer Sweep, Ablation/Landmarks, and Noise-Robustness PDFs
styles = {'-o', ':d', '--s', '-.^', ':v', '-p', '--*', '-.x', ':+', '--h'};
colors = [
    0.00, 0.35, 0.75;  % PP-HBS
    0.85, 0.15, 0.45;  % IVFS
    0.85, 0.33, 0.10;  % OCF
    0.93, 0.69, 0.13;  % WaLuMI
    0.49, 0.18, 0.56;  % ASPS
    0.15, 0.60, 0.25;  % E-FDPC
    0.30, 0.75, 0.93;  % OPBS
    0.64, 0.08, 0.18;  % CorrGraph
    0.45, 0.45, 0.45;  % MVPCA
    0.15, 0.15, 0.15;  % Uniform
];

% Sweep figure
f_sw = figure('Visible', 'off', 'Units', 'inches', 'Position', [1, 1, 7.2, 2.7]);
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
titles_k = {'(a) Indian Pines Multi-k Sweep', '(b) Pavia University Multi-k Sweep'};
for s_i = 1:2
    ax = nexttile; hold(ax, 'on');
    for mi = 1:numel(sweep_methods)
        lw = 1.05; ms = 4.2;
        if mi == 1, lw = 2.0; ms = 5.2; elseif mi == 2, lw = 1.35; ms = 4.5; end
        plot(ax, k_grid, squeeze(sweep_oa_mean(s_i, :, mi)), styles{mi}, 'Color', colors(mi,:), 'LineWidth', lw, 'MarkerSize', ms);
    end
    xlabel(ax, 'Number of Selected Bands (k)', 'FontSize', 8.5);
    ylabel(ax, '3-Seed RBF-SVM OA (%)', 'FontSize', 8.5);
    title(ax, titles_k{s_i}, 'FontSize', 9, 'FontWeight', 'bold');
    set(ax, 'FontSize', 8, 'XTick', k_grid); grid(ax, 'on'); box(ax, 'on');
    if s_i == 1, ylim(ax, [42 82]); else, ylim(ax, [56 93]); end
end
lg = legend(sweep_methods, 'Orientation', 'horizontal', 'NumColumns', 5, 'FontSize', 7.5);
lg.Layout.Tile = 'south';
exportgraphics(f_sw, fullfile(out_dir, 'fig_sn_sweep.pdf'), 'ContentType', 'vector');
close(f_sw);

% Ablation + Landmark Sensitivity figure (1 x 2)
f_ab = figure('Visible', 'off', 'Units', 'inches', 'Position', [1, 1, 7.2, 2.65]);
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax1 = nexttile;
ab_oa = zeros(5, 2);
for v_i = 1:5
    ab_oa(v_i, 1) = ablation_res(1, v_i).svm.oa_mean;
    ab_oa(v_i, 2) = ablation_res(2, v_i).svm.oa_mean;
end
b_ab = bar(ax1, ab_oa);
b_ab(1).FaceColor = [0.00, 0.38, 0.78]; b_ab(2).FaceColor = [0.85, 0.33, 0.10];
set(ax1, 'XTick', 1:5, 'XTickLabel', {'H_0-Raw', '+Scale', '+Intra', '+H_1', 'Full'}, 'FontSize', 7.8);
ylabel(ax1, '5-Seed RBF-SVM OA (%)', 'FontSize', 8.5); ylim(ax1, [68 92]);
title(ax1, '(a) Component Ablation Study (k = 15)', 'FontSize', 8.8, 'FontWeight', 'bold');
legend(ax1, {'Indian Pines', 'Pavia University'}, 'Location', 'southeast', 'FontSize', 7.5);
grid(ax1, 'on'); box(ax1, 'on');

ax2 = nexttile;
ns_x = [land_sens.n_landmarks];
ns_oa = arrayfun(@(x) x.svm.oa_mean, land_sens);
ns_sd = arrayfun(@(x) x.svm.oa_std, land_sens);
ns_tm = [land_sens.runtime];
yyaxis(ax2, 'left');
errorbar(ax2, ns_x, ns_oa, ns_sd, '-o', 'Color', [0.00, 0.38, 0.78], 'LineWidth', 1.7, 'MarkerSize', 5.5);
ylabel(ax2, 'Indian Pines OA (%)', 'FontSize', 8.5); ylim(ax2, [70 80]);
yyaxis(ax2, 'right');
plot(ax2, ns_x, ns_tm, '--s', 'Color', [0.85, 0.15, 0.45], 'LineWidth', 1.5, 'MarkerSize', 5.5);
ylabel(ax2, 'Runtime (s)', 'FontSize', 8.5); ylim(ax2, [0 190]);
xlabel(ax2, 'Number of Landmarks (n)', 'FontSize', 8.5);
set(ax2, 'XTick', ns_x, 'FontSize', 8);
title(ax2, '(b) Landmark Count Sensitivity', 'FontSize', 8.8, 'FontWeight', 'bold');
grid(ax2, 'on'); box(ax2, 'on');
exportgraphics(f_ab, fullfile(out_dir, 'fig_sn_ablation_landmarks.pdf'), 'ContentType', 'vector');
close(f_ab);

% 4-panel Robustness figure (2 x 2) using 5-Draw Multi-Noise & Uniform
f_rob = figure('Visible', 'off', 'Units', 'inches', 'Position', [1, 1, 7.2, 4.7]);
tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

all_10_names = {'PP-HBS', 'IVFS', 'OCF', 'WaLuMI', 'ASPS', 'E-FDPC', 'OPBS', 'CorrGraph', 'MVPCA', 'Uniform'};
ip_noise_m = zeros(3, 10); pu_noise_m = zeros(3, 10); ip_clean_pct_m = zeros(3, 10);
ip_noise_m(1, :) = squeeze(sweep_oa_mean(1, 3, :))';
pu_noise_m(1, :) = squeeze(sweep_oa_mean(2, 3, :))';
ip_noise_m(2:3, 1:9) = squeeze(mean(multidraw_oa(1, :, :, :), 3));
pu_noise_m(2:3, 1:9) = squeeze(mean(multidraw_oa(2, :, :, :), 3));
ip_noise_m(2:3, 10)  = squeeze(mean(unif_draw_oa(1, :, :), 3))';
pu_noise_m(2:3, 10)  = squeeze(mean(unif_draw_oa(2, :, :), 3))';

ip_clean_pct_m(1, :) = 100.0;
ip_clean_pct_m(2:3, 1:9) = 100.0 * squeeze(mean(multidraw_clean_cnt(1, :, :, :), 3)) / 15.0;
ip_clean_pct_m(2:3, 10)  = 100.0 * squeeze(mean(unif_draw_clean(1, :, :), 3))' / 15.0;

ax1 = nexttile; hold(ax1, 'on');
for mi = 1:10
    lw = 1.05; ms = 4.2; if mi==1, lw=2.0; ms=5.0; elseif mi==2, lw=1.35; ms=4.4; end
    plot(ax1, [0 10 20], ip_noise_m(:,mi), styles{mi}, 'Color', colors(mi,:), 'LineWidth', lw, 'MarkerSize', ms);
end
xlabel(ax1, 'Corrupted Bands (%)', 'FontSize', 8); ylabel(ax1, 'Indian Pines OA (%)', 'FontSize', 8);
title(ax1, '(a) Indian Pines 5-Draw Noise Stress', 'FontSize', 8.5, 'FontWeight', 'bold');
set(ax1, 'XTick', [0 10 20], 'FontSize', 7.5); ylim(ax1, [18 84]); grid(ax1, 'on'); box(ax1, 'on');

ax2 = nexttile;
b_cl = bar(ax2, [0 10 20], ip_clean_pct_m);
for mi = 1:10, b_cl(mi).FaceColor = colors(mi,:); end
xlabel(ax2, 'Corrupted Bands (%)', 'FontSize', 8); ylabel(ax2, 'Selected Clean Bands (%)', 'FontSize', 8);
title(ax2, '(b) Indian Pines Clean-Band Precision', 'FontSize', 8.5, 'FontWeight', 'bold');
set(ax2, 'XTick', [0 10 20], 'FontSize', 7.5); ylim(ax2, [0 108]); grid(ax2, 'on'); box(ax2, 'on');

ax3 = nexttile; hold(ax3, 'on');
for mi = 1:10
    lw = 1.05; ms = 4.2; if mi==1, lw=2.0; ms=5.0; elseif mi==2, lw=1.35; ms=4.4; end
    plot(ax3, [0 10 20], pu_noise_m(:,mi), styles{mi}, 'Color', colors(mi,:), 'LineWidth', lw, 'MarkerSize', ms);
end
xlabel(ax3, 'Corrupted Bands (%)', 'FontSize', 8); ylabel(ax3, 'PaviaU OA (%)', 'FontSize', 8);
title(ax3, '(c) PaviaU 5-Draw Noise Stress', 'FontSize', 8.5, 'FontWeight', 'bold');
set(ax3, 'XTick', [0 10 20], 'FontSize', 7.5); ylim(ax3, [45 93]); grid(ax3, 'on'); box(ax3, 'on');

ax4 = nexttile; hold(ax4, 'on');
low_plot_idx = [1:7, 10];
low_oa_full = [low_sample_oa, uniform_low_sample_oa(:)];
for li = 1:numel(low_plot_idx)
    ci = low_plot_idx(li);
    lw = 1.05; ms = 4.2; if ci==1, lw=2.0; ms=5.0; elseif ci==2, lw=1.35; ms=4.4; end
    plot(ax4, train_ratios_grid*100, low_oa_full(:,li), styles{ci}, 'Color', colors(ci,:), 'LineWidth', lw, 'MarkerSize', ms);
end
xlabel(ax4, 'Training Samples (%)', 'FontSize', 8); ylabel(ax4, 'Indian Pines OA (%)', 'FontSize', 8);
title(ax4, '(d) Low-Training-Sample Sensitivity', 'FontSize', 8.5, 'FontWeight', 'bold');
set(ax4, 'XTick', [2 5 10 15], 'FontSize', 7.5); ylim(ax4, [52 84]); grid(ax4, 'on'); box(ax4, 'on');

lg2 = legend(ax1, all_10_names, 'Orientation', 'horizontal', 'NumColumns', 5, 'FontSize', 7.2);
lg2.Layout.Tile = 'south';
exportgraphics(f_rob, fullfile(out_dir, 'fig_sn_robustness.pdf'), 'ContentType', 'vector');
close(f_rob);

% Controlled ablation & common-sample / boundary figure (1 x 2)
f_ctrl = figure('Visible', 'off', 'Units', 'inches', 'Position', [1, 1, 7.2, 2.7]);
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ax_c1 = nexttile;
ctrl_oa_mat = zeros(4, 4); % rows: IP Clean, IP Noisy, PaviaU Clean, PaviaU Noisy; cols: DistMat, H0, H0+H1, UnifScr
for m = 1:4
    ctrl_oa_mat(1, m) = ctrl_res(1, 1, m).oa_mean;
    ctrl_oa_mat(2, m) = ctrl_res(1, 2, m).oa_mean;
    ctrl_oa_mat(3, m) = ctrl_res(2, 1, m).oa_mean;
    ctrl_oa_mat(4, m) = ctrl_res(2, 2, m).oa_mean;
end
bc1 = bar(ax_c1, ctrl_oa_mat);
c_bar_cols = [0.85 0.33 0.10; 0.15 0.60 0.25; 0.00 0.38 0.78; 0.45 0.45 0.45];
for m = 1:4, bc1(m).FaceColor = c_bar_cols(m, :); end
set(ax_c1, 'XTick', 1:4, 'XTickLabel', {'IP Clean', 'IP 20% Noise', 'PaviaU Clean', 'PaviaU 20%'}, 'FontSize', 7.2);
ylabel(ax_c1, 'RBF-SVM OA (%)', 'FontSize', 8.2); ylim(ax_c1, [66 98]);
title(ax_c1, '(a) Controlled Loss Comparison (Fixed Mask/Pool)', 'FontSize', 8.5, 'FontWeight', 'bold');
legend(ax_c1, {'DistMat-Norm', 'H_0-Only', 'H_0+H_1 (PP-HBS)', 'Uniform-Screened'}, 'FontSize', 6.5, 'NumColumns', 2, 'Location', 'northwest');
grid(ax_c1, 'on'); box(ax_c1, 'on');

ax_c2 = nexttile;
c5k_mat = zeros(4, 3); % Full-Cube PP-HBS, Common-5k PP-HBS (NoSp), Common-5k IVFS
for d = 1:4
    c5k_mat(d, 1) = part1(d).results(2).svm.oa_mean;
    c5k_mat(d, 2) = common5k_res(d).pp_5k_nos.oa_mean;
    c5k_mat(d, 3) = common5k_res(d).ivfs.oa_mean;
end
bc2 = bar(ax_c2, c5k_mat);
bc2(1).FaceColor = [0.00 0.38 0.78]; bc2(2).FaceColor = [0.30 0.75 0.93]; bc2(3).FaceColor = [0.85 0.15 0.45];
set(ax_c2, 'XTick', 1:4, 'XTickLabel', {'Indian Pines', 'Salinas', 'PaviaU', 'PaviaC'}, 'FontSize', 7.2);
ylabel(ax_c2, '5-Seed RBF-SVM OA (%)', 'FontSize', 8.2); ylim(ax_c2, [68 101]);
title(ax_c2, '(b) Common 5,000-Pixel Sample vs Full Scene', 'FontSize', 8.5, 'FontWeight', 'bold');
legend(ax_c2, {'PP-HBS (45k+2D)', 'PP-HBS (5k Shared)', 'IVFS (5k Shared)'}, 'FontSize', 6.8, 'Location', 'southeast');
grid(ax_c2, 'on'); box(ax_c2, 'on');

exportgraphics(f_ctrl, fullfile(out_dir, 'fig_sn_round2_controls.pdf'), 'ContentType', 'vector');
close(f_ctrl);

fprintf('\nExported all Springer Nature vector figures to %s\n', out_dir);
