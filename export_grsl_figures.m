%% EXPORT_GRSL_FIGURES
%  Generates crisp IEEE-GRSL double-column vector PDF figures directly from
%  the verified journal_suite_results.mat dataset.

load('journal_suite_results.mat');
load('round2_revision_results.mat');
if ~exist('manuscript', 'dir'), mkdir('manuscript'); end

styles = {'-o', ':d', '--s', '-.^', ':v', '-p', '--*', '-.x', ':+', '--h'};
colors = [
    0.00, 0.35, 0.75;  % PP-HBS (bold blue)
    0.85, 0.15, 0.45;  % IVFS (magenta-crimson)
    0.85, 0.33, 0.10;  % OCF
    0.93, 0.69, 0.13;  % WaLuMI
    0.49, 0.18, 0.56;  % ASPS
    0.15, 0.60, 0.25;  % E-FDPC
    0.30, 0.75, 0.93;  % OPBS
    0.64, 0.08, 0.18;  % CorrGraph
    0.45, 0.45, 0.45;  % MVPCA
    0.15, 0.15, 0.15;  % Uniform
];

%% Figure 1: Multi-k RBF-SVM Accuracy Curves (1 x 2 double-column)
f1 = figure('Visible', 'off', 'Units', 'inches', 'Position', [1, 1, 7.2, 2.55]);
t1 = tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

titles_k = {'(a) Indian Pines', '(b) Pavia University'};
for s_i = 1:2
    ax = nexttile; hold(ax, 'on');
    for mi = 1:numel(sweep_methods)
        lw = 1.05; ms = 4.2;
        if mi == 1, lw = 2.0; ms = 5.2; elseif mi == 2, lw = 1.35; ms = 4.5; end
        plot(ax, k_grid, squeeze(sweep_oa_mean(s_i, :, mi)), styles{mi}, ...
            'Color', colors(mi, :), 'LineWidth', lw, 'MarkerSize', ms);
    end
    xlabel(ax, 'Number of Selected Bands (k)', 'FontSize', 8.5);
    ylabel(ax, 'RBF-SVM OA (%)', 'FontSize', 8.5);
    title(ax, titles_k{s_i}, 'FontSize', 9, 'FontWeight', 'bold');
    set(ax, 'FontSize', 8, 'XTick', k_grid);
    grid(ax, 'on'); box(ax, 'on');
    if s_i == 1
        ylim(ax, [42 82]);
    else
        ylim(ax, [56 93]);
    end
end
lg1 = legend(sweep_methods, 'Orientation', 'horizontal', 'NumColumns', 5, 'FontSize', 7.5);
lg1.Layout.Tile = 'south';
exportgraphics(f1, fullfile('manuscript', 'fig_grsl_sweep.pdf'), 'ContentType', 'vector');
close(f1);

%% Figure 2: Robustness Suite (1 x 3 double-column: 5-Draw Noise Stress & Low-Sample with Uniform)
f2 = figure('Visible', 'off', 'Units', 'inches', 'Position', [1, 1, 7.2, 2.35]);
t2 = tiledlayout(1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

% Concatenate 0% clean 3-seed baseline + 10%/20% 5-draw means across all 10 methods
all_10_names = {'PP-HBS', 'IVFS', 'OCF', 'WaLuMI', 'ASPS', 'E-FDPC', 'OPBS', 'CorrGraph', 'MVPCA', 'Uniform'};
ip_noise_curve = zeros(3, 10);
pu_noise_curve = zeros(3, 10);
ip_noise_curve(1, :) = squeeze(sweep_oa_mean(1, 3, :))'; % k=15 clean (0%)
pu_noise_curve(1, :) = squeeze(sweep_oa_mean(2, 3, :))';
ip_noise_curve(2:3, 1:9) = squeeze(mean(multidraw_oa(1, :, :, :), 3));
pu_noise_curve(2:3, 1:9) = squeeze(mean(multidraw_oa(2, :, :, :), 3));
ip_noise_curve(2:3, 10)  = squeeze(mean(unif_draw_oa(1, :, :), 3))';
pu_noise_curve(2:3, 10)  = squeeze(mean(unif_draw_oa(2, :, :), 3))';

% Panel (a): Indian Pines 5-Draw Noise-Band Corruption OA
ax1 = nexttile; hold(ax1, 'on');
for mi = 1:10
    lw = 1.05; ms = 4.0;
    if mi == 1, lw = 2.0; ms = 5.0; elseif mi == 2, lw = 1.35; ms = 4.4; end
    plot(ax1, [0 10 20], ip_noise_curve(:, mi), styles{mi}, ...
        'Color', colors(mi, :), 'LineWidth', lw, 'MarkerSize', ms);
end
xlabel(ax1, 'Corrupted Bands (%)', 'FontSize', 8);
ylabel(ax1, 'Indian Pines OA (%)', 'FontSize', 8);
title(ax1, '(a) 5-Draw IP Noise Stress', 'FontSize', 8.5, 'FontWeight', 'bold');
set(ax1, 'FontSize', 7.5, 'XTick', [0 10 20]); ylim(ax1, [18 84]);
grid(ax1, 'on'); box(ax1, 'on');

% Panel (b): Pavia University 5-Draw Noise-Band Corruption OA
ax2 = nexttile; hold(ax2, 'on');
for mi = 1:10
    lw = 1.05; ms = 4.0;
    if mi == 1, lw = 2.0; ms = 5.0; elseif mi == 2, lw = 1.35; ms = 4.4; end
    plot(ax2, [0 10 20], pu_noise_curve(:, mi), styles{mi}, ...
        'Color', colors(mi, :), 'LineWidth', lw, 'MarkerSize', ms);
end
xlabel(ax2, 'Corrupted Bands (%)', 'FontSize', 8);
ylabel(ax2, 'PaviaU OA (%)', 'FontSize', 8);
title(ax2, '(b) 5-Draw PaviaU Noise Stress', 'FontSize', 8.5, 'FontWeight', 'bold');
set(ax2, 'FontSize', 7.5, 'XTick', [0 10 20]); ylim(ax2, [45 93]);
grid(ax2, 'on'); box(ax2, 'on');

% Panel (c): Low-Training-Sample Ratio on Indian Pines (including Uniform)
ax3 = nexttile; hold(ax3, 'on');
low_plot_idx = [1:7, 10]; % PP-HBS..OPBS plus Uniform
low_oa_full = [low_sample_oa, uniform_low_sample_oa(:)];
for li = 1:numel(low_plot_idx)
    ci = low_plot_idx(li);
    lw = 1.05; ms = 4.0;
    if ci == 1, lw = 2.0; ms = 5.0; elseif ci == 2, lw = 1.35; ms = 4.4; end
    plot(ax3, train_ratios_grid * 100, low_oa_full(:, li), styles{ci}, ...
        'Color', colors(ci, :), 'LineWidth', lw, 'MarkerSize', ms);
end
xlabel(ax3, 'Training Samples (%)', 'FontSize', 8);
ylabel(ax3, 'Indian Pines OA (%)', 'FontSize', 8);
title(ax3, '(c) Low-Sample Robustness', 'FontSize', 8.5, 'FontWeight', 'bold');
set(ax3, 'FontSize', 7.5, 'XTick', [2 5 10 15]); ylim(ax3, [52 84]);
grid(ax3, 'on'); box(ax3, 'on');

lg2 = legend(ax1, all_10_names, 'Orientation', 'horizontal', 'NumColumns', 5, 'FontSize', 7.5);
lg2.Layout.Tile = 'south';
exportgraphics(f2, fullfile('manuscript', 'fig_grsl_robustness.pdf'), 'ContentType', 'vector');
close(f2);

fprintf('Exported manuscript/fig_grsl_sweep.pdf and manuscript/fig_grsl_robustness.pdf\n');
