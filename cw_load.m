function [X, y, featName] = cw_load(dataDir, featSet, dayCond)
% CW_LOAD  Assemble the 10-user acceleration dataset for one condition.
%
%   [X, y] = CW_LOAD(dataDir, featSet, dayCond)
%
%   dataDir  path to the CW-Data folder
%   featSet  'FreqD' (43 feats) | 'TimeD' (88) | 'TimeD_FreqD' (131)
%   dayCond  'FDay' (first day / same-day) | 'MDay' (multiple day / cross-day)
%
%   X        (360 x NF) feature matrix, rows = samples
%   y        (360 x 1)  user label, 1..10
%
%   Each of the 60 .mat files holds a single 36 x NF matrix. The variable
%   name inside the file depends on the feature set, hence the lookup below.

switch featSet
    case 'FreqD',       varName = 'Acc_FD_Feat_Vec';
    case 'TimeD',       varName = 'Acc_TD_Feat_Vec';
    case 'TimeD_FreqD', varName = 'Acc_TDFD_Feat_Vec';
    otherwise, error('cw_load:badFeatSet', 'Unknown feature set "%s".', featSet);
end

nUsers = 10;
X = [];
y = [];

for u = 1:nUsers
    fname = sprintf('U%02d_Acc_%s_%s.mat', u, featSet, dayCond);
    fpath = fullfile(dataDir, fname);
    if ~isfile(fpath)
        error('cw_load:missingFile', 'Cannot find %s', fpath);
    end

    S = load(fpath);
    if ~isfield(S, varName)
        error('cw_load:badVar', 'Variable %s not found in %s', varName, fname);
    end
    Xu = S.(varName);                      

    X = [X; Xu];                            
    y = [y; repmat(u, size(Xu,1), 1)];      
end

featName = arrayfun(@(k) sprintf('%s_f%03d', featSet, k), ...
    1:size(X,2), 'UniformOutput', false);
end
