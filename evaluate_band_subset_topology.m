function metrics = evaluate_band_subset_topology(X, S, ref, max_radius, compute_h1)
% EVALUATE_BAND_SUBSET_TOPOLOGY Evaluates algebraic-topological preservation of band subset S.
%
%   metrics = evaluate_band_subset_topology(X, S, ref, max_radius, compute_h1)
%
%   Inputs:
%     X          - n x B superpixel / landmark matrix.
%     S          - Vector of selected band indices (1..B).
%     ref        - Optional struct with cached full-band reference:
%                  .w_ref, .D_ref, .dgm0_ref, .dgm1_ref, .grid_eps, .b0_ref, .b1_ref
%     max_radius - Optional VR radius cap (default: Inf).
%     compute_h1 - Logical flag for H1 computation (default: true).
%
%   Outputs:
%     metrics - Struct with fields:
%               .w2_h0, .w2_h1, .w2_total
%               .gh_bound          (Gromov-Hausdorff / stability upper bound ||d_S - d_ref||_inf)
%               .betti0_l2, .betti1_l2
%               .dgm0, .dgm1, .D_sub

    if nargin < 4 || isempty(max_radius)
        max_radius = Inf;
    end
    if nargin < 5 || isempty(compute_h1)
        compute_h1 = true;
    end

    B = size(X, 2);
    if nargin < 3 || isempty(ref)
        w_ref = ones(B, 1) / B;
        scale_norm = true;
        [dgm0_ref, dgm1_ref, info_ref] = compute_vr_persistence_z2(X, w_ref, max_radius, compute_h1, scale_norm);
        D_ref = info_ref.D;
        max_eps = max(D_ref(:));
        grid_eps = linspace(0, max_eps, 100);
        b0_ref = compute_betti_curve(dgm0_ref, grid_eps, true);
        b1_ref = compute_betti_curve(dgm1_ref, grid_eps, false);
    else
        dgm0_ref = ref.dgm0_ref;
        dgm1_ref = ref.dgm1_ref;
        D_ref = ref.D_ref;
        grid_eps = ref.grid_eps;
        b0_ref = ref.b0_ref;
        b1_ref = ref.b1_ref;
        if isfield(ref, 'scale_normalize')
            scale_norm = ref.scale_normalize;
        else
            scale_norm = true;
        end
    end

    S = unique(S(:)');
    w_sub = zeros(B, 1);
    w_sub(S) = 1.0 / numel(S);

    [dgm0, dgm1, info_sub] = compute_vr_persistence_z2(X, w_sub, max_radius, compute_h1, scale_norm);
    D_sub = info_sub.D;

    w2_h0_sq = wasserstein_diagram_dist(dgm0, dgm0_ref);
    if compute_h1
        w2_h1_sq = wasserstein_diagram_dist(dgm1, dgm1_ref);
    else
        w2_h1_sq = 0.0;
    end

    % Stability / Gromov-Hausdorff distortion upper bound on the same vertex set
    gh_bound = max(abs(D_sub(:) - D_ref(:)));

    % Betti-curve L2 discrepancies
    b0_sub = compute_betti_curve(dgm0, grid_eps, true);
    b1_sub = compute_betti_curve(dgm1, grid_eps, false);
    de = grid_eps(2) - grid_eps(1);
    betti0_l2 = sqrt(sum((b0_sub - b0_ref) .^ 2) * de);
    betti1_l2 = sqrt(sum((b1_sub - b1_ref) .^ 2) * de);

    metrics = struct();
    metrics.w2_h0 = sqrt(max(w2_h0_sq, 0));
    metrics.w2_h1 = sqrt(max(w2_h1_sq, 0));
    metrics.w2_total = sqrt(max(w2_h0_sq + w2_h1_sq, 0));
    metrics.gh_bound = gh_bound;
    metrics.betti0_l2 = betti0_l2;
    metrics.betti1_l2 = betti1_l2;
    metrics.dgm0 = dgm0;
    metrics.dgm1 = dgm1;
    metrics.D_sub = D_sub;
    metrics.grid_eps = grid_eps;
    metrics.b0_sub = b0_sub;
    metrics.b1_sub = b1_sub;
end
