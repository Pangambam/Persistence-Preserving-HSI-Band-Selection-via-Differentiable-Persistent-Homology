function stats = eval_svm_hsi(X_all, y, S, train_ratio, seeds, box_c)
% EVAL_SVM_HSI Multi-seed stratified RBF-SVM evaluation via fitcecoc.
%
%   stats = eval_svm_hsi(X_all, y, S, train_ratio, seeds, box_c)
%
%   Standardizes selected k bands using ONLY training fold statistics inside
%   fitcecoc ('Standardize', true), with RBF kernel and one-vs-one coding.
%
%   Outputs:
%     stats - Struct with mean and std across seeds for OA, AA, Kappa, plus arrays.

    if nargin < 5 || isempty(seeds)
        seeds = [2026, 2027, 2028, 2029, 2030];
    end
    if nargin < 6 || isempty(box_c)
        box_c = 10;
    end

    X_sub = X_all(:, S);
    classes = unique(y(y > 0));
    nc = numel(classes);
    n_seeds = numel(seeds);

    oas = zeros(n_seeds, 1);
    aas = zeros(n_seeds, 1);
    kappas = zeros(n_seeds, 1);

    t_svm = templateSVM('KernelFunction', 'rbf', 'Standardize', true, ...
        'KernelScale', 'auto', 'BoxConstraint', box_c);

    for s_i = 1:n_seeds
        rng(seeds(s_i));
        tr_idx = [];
        te_idx = [];
        for c_i = 1:nc
            c = classes(c_i);
            idx_c = find(y == c);
            perm = idx_c(randperm(numel(idx_c)));
            n_tr = max(3, round(train_ratio * numel(perm)));
            tr_idx = [tr_idx; perm(1:n_tr)]; %#ok<AGROW>
            te_idx = [te_idx; perm((n_tr + 1):end)]; %#ok<AGROW>
        end

        X_tr = X_sub(tr_idx, :);
        y_tr = y(tr_idx);
        X_te = X_sub(te_idx, :);
        y_te = y(te_idx);

        mdl = fitcecoc(X_tr, y_tr, 'Learners', t_svm, 'Coding', 'onevsone', 'Verbose', 0);
        y_pred = predict(mdl, X_te);

        cm = zeros(nc, nc);
        for c_r = 1:nc
            mask_r = (y_te == classes(c_r));
            for c_c = 1:nc
                cm(c_r, c_c) = sum(y_pred(mask_r) == classes(c_c));
            end
        end
        total = sum(cm(:));
        oa = sum(diag(cm)) / total;
        row_sums = sum(cm, 2);
        col_sums = sum(cm, 1)';
        aa = mean(diag(cm) ./ max(row_sums, 1));
        pe = sum(row_sums .* col_sums) / (total ^ 2);
        kappa = (oa - pe) / max(1 - pe, 1e-12);

        oas(s_i) = oa * 100;
        aas(s_i) = aa * 100;
        kappas(s_i) = kappa;
    end

    stats = struct();
    stats.oa_mean = mean(oas);
    stats.oa_std = std(oas);
    stats.aa_mean = mean(aas);
    stats.aa_std = std(aas);
    stats.kappa_mean = mean(kappas);
    stats.kappa_std = std(kappas);
    stats.oas = oas;
    stats.aas = aas;
    stats.kappas = kappas;
end
