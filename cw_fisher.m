function [F, interVar, intraVar] = cw_fisher(X, y)
% CW_FISHER  Per-feature discriminability via the inter/intra variance ratio.

%   [F, interVar, intraVar] = CW_FISHER(X, y)

%   intraVar(j)  mean within-user variance of feature j  (consistency:  low is good)
%   interVar(j)  variance of the per-user means of feature j (distinctiveness: high is good)
%   F(j)         interVar(j) / intraVar(j)

users = unique(y);
nU    = numel(users);
nF    = size(X, 2);

userMean = zeros(nU, nF);
userVar  = zeros(nU, nF);

for i = 1:nU
    Xu = X(y == users(i), :);
    userMean(i,:) = mean(Xu, 1);
    userVar(i,:)  = var(Xu, 0, 1);
end

intraVar = mean(userVar, 1);        % average within-user variance
interVar = var(userMean, 0, 1);     % spread of the user means

% Guard against constant features (zero within-user variance).
denom = intraVar;
denom(denom < eps) = eps;
F = interVar ./ denom;
end
