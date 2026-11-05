%% U and TI profiles 7HP
close all
clear all
clc

%% scelta caso
caso = [{'static'};{'surge_lf'};{'pitch_lf'}];
distanza =  [2 3 4 5];

disk = 1; % 1 -> plot disk
disco = 'diskA';

PTV = 0; % 1 -> plot PTV
correction_PTV = 1;

colori = [0.5 0.5 0.5; ...  %grey - static
            1 0 0; ...      %red - surge lf
            0 0 1];         %blue - pitch lf
casolegend=[{'static'};{'surge_{LF}'};{'pitch_{LF}'}];

for jj = 1:length(caso)
    for ii = 1:length(distanza)

        if PTV
        % Carico dati PTV
        [velocity_PTV,heights_PTV] = computeVeloPTV(caso{jj},distanza(ii),correction_PTV);
        figure(149); hold on
        subplot(1,length(distanza),ii)
        if ~isnan(velocity_PTV)
            plot(velocity_PTV,heights_PTV,'--','Color',colori(jj,:),'LineWidth',1,'DisplayName',['wtm ' char(casolegend(jj)) ' PTV']);
        end
        end

        % Carico dati 7HP
        
        if disk
        % data disk
        [velocity_7hp,Iu,heights_7hp] = computeVelo7HPv2(caso{jj},distanza(ii),disco);
        % velocity u - disk
        figure(149); hold on
        subplot(1,length(distanza),ii)
        plot(velocity_7hp./4,(heights_7hp-100)./1000./1.2,'o-','Color', colori(jj,:),...
            'MarkerSize',8,'LineWidth',2,'DisplayName',['disk ' char(casolegend(jj))]);
        % TI - disk
        figure(150); hold on;
        subplot(1,length(distanza),ii)
        plot(Iu*100,(heights_7hp-100)./1000./1.2,'o-','Color', colori(jj,:),...
            'MarkerSize',8,'LineWidth',2,'DisplayName',['disk ' char(casolegend(jj))]);


        % wake expansion - disk
        z90 = interp1(velocity_7hp./4, heights_7hp-100, 0.95);
        figure(151); hold on;
        plot(distanza(ii),z90/1000/1.2,'o','Color', colori(jj,:),...
            'MarkerSize',8,'LineWidth',2,'DisplayName',['disk ' char(casolegend(jj))]);
        end

        
        % data wtm
        [velocity_7hp,Iu,heights_7hp] = computeVelo7HPv2(caso{jj},distanza(ii),'wtm1');
        % velocity u - wtm
        figure(149); hold on
        subplot(1,length(distanza),ii)
        plot(velocity_7hp./4,(heights_7hp-100)./1000./1.2,'x:','Color', colori(jj,:),...
            'MarkerSize',8,'LineWidth',2,'DisplayName',['wtm ' char(casolegend(jj))]);
        grid off; grid on; grid minor; box on;
        xlabel('U/Uref (-)')
        ylabel('z/D (-)')
        title(sprintf('%dD',distanza(ii)))
        xlim([0.2 1.1])
        %legend('show')
        %legend('Location', 'southeast')
        % TI - wtm
        figure(150); hold on
        subplot(1,length(distanza),ii)
        plot(Iu*100,(heights_7hp-100)./1000./1.2,'x:','Color', colori(jj,:),...
            'MarkerSize',8,'LineWidth',2,'DisplayName',['wtm ' char(casolegend(jj))]);
        grid off; grid on; grid minor; box on;
        xlabel('Iu (%)')
        ylabel('z/D (-)')
        title(sprintf('%dD',distanza(ii)))
        xlim([0 40])
        %legend('show')

        % wake expansion - wtm
        z90 = interp1(velocity_7hp./4, heights_7hp-100, 0.95);
        figure(151); hold on;
        plot(distanza(ii),z90/1000/1.2,'x','Color', colori(jj,:),...
            'MarkerSize',8,'LineWidth',2,'DisplayName',['wtm ' char(casolegend(jj))]);
        xlabel('x/D')
        ylabel('z/D | 95%U')
        xlim([0 6])
        ylim([0 1])
        title('wake expansion')
        grid off; grid on; grid minor; box on;
%         legend('show')




    end
end

str=[{'Grey -> Static'}; {'Red -> Surge LF'}; {'Blue -> Pitch LF'}; {' '}; {'O -> Disk'}; {'X -> WTM'}; {' '}];

figure(149)
legend("show")
legend('Location', 'northwest')
set(legend, 'ItemTokenSize', [20, 18]);
set(legend, 'FontSize', 8);
% annotation('textbox',[.01 .4 0.08 .2],'String',str)
sgtitle('U')
% set(gcf,"Position", [9          78        1496         780])
set(gcf,"Position", [9          78        860         420])

% savefig('figs/fig_U_WtmDisk_StaticSurgePitch_D2345')              <- choose how to save
% savefig('figs/fig_U_Wtm_StaticSurgePitch_D2345_vsPTV')


figure(150)
legend("show")
legend('Location', 'northeast')
set(legend, 'ItemTokenSize', [20, 18]);
set(legend, 'FontSize', 8);
% annotation('textbox',[.01 .4 0.08 .2],'String',str)
sgtitle('TI')
% set(gcf,"Position", [9          78        1496         780])
set(gcf,"Position", [9          78        860         420])

% savefig('figs/fig_TI_WtmDisk_StaticSurgePitch_D2345')






