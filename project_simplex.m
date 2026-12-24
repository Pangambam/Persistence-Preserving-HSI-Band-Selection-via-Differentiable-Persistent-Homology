function w = project_simplex(v)
% PROJECT_SIMPLEX Euclidean projection onto the probability simplex.
%   w = project_simplex(v) projects vector v onto {w >= 0, sum(w) = 1}
%   using the O(B log B) sorting algorithm of Duchi et al. (2008).

    v = v(:);
    B = numel(v);
    u = sort(v, 'descend');
    cssv = cumsum(u) - 1;
    ind = (1:B)';
    cond = u - cssv ./ ind > 0;
    rho = find(cond, 1, 'last');
    if isempty(rho)
        w = ones(B, 1) / B;
        return;
    end
    theta = cssv(rho) / rho;
    w = max(v - theta, 0);
end
