function [velocity,Iu,heights] = computeVelo7HPv2(caso,distanza,disco)
%% Identify txt file to upload
Tabella= readtable('testdiary7HP.xlsx',...
    'Sheet','PD','Range','A1:K59'); %excel with reference of data file name

id1 = strcmpi(Tabella.wtm_disk,disco);
id2 = strcmpi(Tabella.motion,caso);
id3 = Tabella.x_D == distanza;
id4 = strcmpi(Tabella.floor,'yes');
id5 = Tabella.rep == 1;

%% Load measurement file as a table (handles header + names)
dataFolder = 'Data7HPpost/';
addpath(dataFolder)
files = dir(fullfile(dataFolder, ['post_rec',num2str(Tabella.ACQ(id1&id2&id3&id4&id5)),'.txt']));


if ~isnan(Tabella.ACQ_continued(id1&id2&id3&id4&id5)) % more than 1 file 
    output_data = load(files.name);
    quote = output_data(:,1)+output_data(:,2);
    heights = unique(quote(mod(quote, 100) == 0));

    for ii = 1:length(heights)
        velocity(ii) = abs(mean(output_data(quote==heights(ii),4)))';
        std_velo(ii) = std(output_data(quote==heights(ii),4))';
        Iu(ii) = std_velo(ii)./velocity(ii);
    end

    files2 = dir(fullfile(dataFolder, ['post_rec',num2str(Tabella.ACQ_continued(id1&id2&id3&id4&id5)),'.txt']));
    output_data2 = load(files2.name);

    quote2 = output_data2(:,1)+output_data2(:,2);
    heights2 = unique(quote2(mod(quote2, 100) == 0));

    for ii = 1:length(heights2)
        velocity2(ii) = abs(mean(output_data2(quote2==heights2(ii),4)))';
        std_velo2(ii) = std(output_data2(quote2==heights2(ii),4))';
        Iu2(ii) = std_velo2(ii)./velocity2(ii);
    end

    heights = [heights;heights2];
    velocity = [velocity';velocity2']';
    Iu = [Iu'; Iu2'];
    [heights,indici] = sort(heights);
    velocity = velocity(indici);
    Iu = Iu(indici);

else % 1 file only
    output_data = load(files.name);
    quote = output_data(:,1)+output_data(:,2);
    heights = unique(quote(mod(quote, 100) == 0));

    for ii = 1:length(heights)
        velocity(ii) = abs(mean(output_data(quote==heights(ii),4)))';
        std_velo(ii) = std(output_data(quote==heights(ii),4))';
        Iu(ii) = std_velo(ii)./velocity(ii);
    end

end


end