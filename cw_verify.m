function ver = cw_verify(scores, yte, nThresh)
% CW_VERIFY  Biometric verification metrics (FAR, FRR, EER) from network scores.

%   ver = CW_VERIFY(scores, yte, nThresh)

%   scores   nClass x nSamples softmax outputs from the trained patternnet
%   yte      true labels (nSamples x 1)
%   nThresh  number of threshold steps [1001]

if nargin < 3 || isempty(nThresh), nThresh = 1001; end

nClass = size(scores, 1);
yte    = yte(:);
thr    = linspace(0, 1, nThresh);

FAR = zeros(1, nThresh);
FRR = zeros(1, nThresh);
perUserEER = zeros(1, nClass);

genAll = [];
impAll = [];

for u = 1:nClass
    su  = scores(u, :)';        % score for the claim "this is user u" 
    gen = su(yte == u);         % genuine attempts
    imp = su(yte ~= u);         % impostor attempts

    genAll = [genAll; gen];    %#ok<AGROW> 
    impAll = [impAll; imp];    %#ok<AGROW>

    farU = arrayfun(@(t) mean(imp >= t), thr);
    frrU = arrayfun(@(t) mean(gen <  t), thr);
    perUserEER(u) = local_eer(farU, frrU);
end

% Pooled curves across all users
for k = 1:nThresh
    FAR(k) = mean(impAll >= thr(k));
    FRR(k) = mean(genAll <  thr(k));
end

ver.thr        = thr;
ver.FAR        = FAR;
ver.FRR        = FRR;
ver.EER        = local_eer(FAR, FRR);
ver.perUserEER = perUserEER;
ver.meanUserEER= mean(perUserEER);

% Operating points of practical interest
ver.FRR_at_FAR1 = interp_at(FAR, FRR, 0.01);
ver.FRR_at_FAR5 = interp_at(FAR, FRR, 0.05);
end


function e = local_eer(FAR, FRR)
% Equal error rate: the crossing point of the FAR and FRR curves.
d = FAR - FRR;
i = find(d <= 0, 1, 'first');
if isempty(i)
    e = FRR(end);
elseif i == 1
    e = (FAR(1) + FRR(1)) / 2;
else
    % Linear interpolation between the two bracketing thresholds.
    d1 = d(i-1); d2 = d(i);
    w  = d1 / (d1 - d2 + eps);
    e  = (1-w) * (FAR(i-1)+FRR(i-1))/2 + w * (FAR(i)+FRR(i))/2;
end
end


function v = interp_at(FAR, FRR, target)

% FRR at a given FAR operating point.
i = find(FAR <= target, 1, 'first');
if isempty(i), v = NaN; else, v = FRR(i); end
end
