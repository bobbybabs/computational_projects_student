%%

set(groot,'defaultAxesTickLabelInterpreter','latex');
set(groot,'defaultLegendInterpreter','latex');
set(groot,'defaultTextInterpreter','latex');
set(groot,'defaultAxesFontSize',18);


%
%------------- Generate combinations N choose K
%k = 2;  % number of electrons
%n = k * 2;
%[basis] = genCombo(n,k); % TODO Need a better way; this algo uses permutations and blows up quickly

% just read the basis
% k = 2;
% basis = load("basis-4-choose-2.txt");

% k = 4;
% basis = load("basis-8-choose-4.txt");

k = 8;
basis = load("basis-16-choose-8.txt");

% k = 16;
% basis = load("basis-32-choose-16.txt");


%%
% Brute Force for finding Hubbard model hamiltonian
numStates = numel(basis);
H = zeros(numStates, numStates); %Hamiltonian
U = 1;
t = 1;
negMult =0;

for i = 1:numStates
    %---------- --------------------Do the interaction
    %-----------   apply up operators annihilate then create
    pos=1;
    for j = 1:(k-1)
        [neg,newBasis, isZero] = applyOperator(basis(i), pos, 1); % annihilate
        if(isZero == 0) %all is well........ create
            negMult = neg;
            [neg,newBasis, isZero] = applyOperator(newBasis, pos+2, 0); % create 
            if(isZero == 0)
                negMult = negMult * neg;
                H(i,find(basis == newBasis)) = -t * negMult;
            end
        end
        pos = pos + 2;
    end
    % hermitian
    pos=1;
    for j = 1:(k-1)
        [neg,newBasis, isZero] = applyOperator(basis(i), pos+2, 1); % annihilate
        if(isZero == 0) %all is well........ create
            negMult = neg;
            [neg,newBasis, isZero] = applyOperator(newBasis, pos, 0); % create 
            if(isZero == 0)
                negMult = negMult * neg;
                H(i,find(basis == newBasis)) = -t * negMult;
            end
        end
        pos = pos + 2;
    end
    %-----------   apply down operators annihilate then create
    pos=2;
    for j = 1:(k-1)
        [neg,newBasis, isZero] = applyOperator(basis(i), pos, 1); % annihilate
        if(isZero == 0) %all is well........ create
            negMult = neg;
            [neg,newBasis, isZero] = applyOperator(newBasis, pos+2, 0); % create 
            if(isZero == 0)
                negMult = negMult * neg;
                H(i,find(basis == newBasis)) = -t * negMult;
            end
        end
        pos = pos + 2;
    end
    % hermitian
    pos=2;
    for j = 1:(k-1)
        [neg,newBasis, isZero] = applyOperator(basis(i), pos+2, 1); % annihilate
        if(isZero == 0) %all is well........ create
            negMult = neg;
            [neg,newBasis, isZero] = applyOperator(newBasis, pos, 0); % create 
            if(isZero == 0)
                negMult = negMult * neg;
                H(i,find(basis == newBasis)) = -t * negMult;
            end
        end
        pos = pos + 2;
    end

    %---------- Do the self energy
    tmp = basis(i);
    for e = 1:k
        if(bitget(tmp,2) == 1 && bitget(tmp,1) == 1)
            H(i,i) = H(i,i) + 1;
        end
        tmp = bitshift(tmp,-2);
    end
    H(i,i) = H(i,i) * U; 
end % for all states

%H
%issymmetric(H)
groundState = min(eig(H))



%%

GSt = [ -1.5616 , -3.5754 , -7.6948];
enbr = [2,4,8];
figure
plot(enbr,GSt,'b+-','LineWidth',2,'MarkerSize',9)
xlabel('$\#$ of electrons','FontSize',17)
ylabel('Ground state energy [eV]','FontSize',17)
title('1D Hubbard model ground state','FontSize',17)



%%
figure
hold on;
xlim([0 3]);
ylim([-9 12]);
set(gca,'ydir','normal');
set(gca,'ytick',-9:1:12);
ylabelString = get(gca,'yticklabel');
set(gca,'linewidth',3);
set(gca,'yticklabel',ylabelString);
set(gca,'fontsize',14);
ylabel('Energy level [eV]','FontSize',16);
set(gca,'xtick',[]);
set(gca,'xcolor',[1 1 1]);
set(gca,'fontweight','bold');
title('Energy levels of 1D Hubbard model','FontSize',17)
%plot for 2 electrons
itransition = 0;
energy = -1.5616;
plot([itransition + 0.5 itransition + 1],[energy energy],'k','LineWidth',5);
text(itransition+0.75,energy - 0.6,['$E_g \ = \ $',num2str(energy,'%.2f')], ...
    'horizontalalignment','center','fontsize',13,'fontweight','bold');
energy = 0;%times 3
plot([itransition + 0.5 itransition + 1],[energy energy],'k','LineWidth',5);
text(itransition+0.75,energy+0.4,[num2str(energy,'%.2f'),'\ ($\times3$)'], ...
    'horizontalalignment','center','fontsize',13,'fontweight','bold');
energy = 1;
plot([itransition + 0.5 itransition + 1],[energy energy],'k','LineWidth',5);
text(itransition+0.75,energy+0.5,num2str(energy,'%.2f'), ...
    'horizontalalignment','center','fontsize',13,'fontweight','bold');
energy = 2.5616;
plot([itransition + 0.5 itransition + 1],[energy energy],'k','LineWidth',5);
text(itransition+0.75,energy+0.6,['$E_{max} \ = \ $',num2str(energy,'%.2f')], ...
    'horizontalalignment','center','fontsize',13,'fontweight','bold');
text(itransition+0.75, 9, '2 e$^-$', ...
    'horizontalalignment','center','fontsize',14,'fontweight','bold','Color','k');

%plot for 4 electrons
itransition =   1;
energy = -3.5754;
plot([itransition + 0.5 itransition + 1],[energy energy],'b','LineWidth',5);
text(itransition+0.75,energy-0.6,['$E_g \ = \ $',num2str(energy,'%.2f')], ...
    'horizontalalignment','center','fontsize',13,'fontweight','bold');
energy = -2.5967;%times 3
plot([itransition + 0.5 itransition + 1],[energy energy],'b','LineWidth',5);
text(itransition+0.75,energy+0.5,[num2str(energy,'%.2f'),'\ ($\times 3$)'], ...
    'horizontalalignment','center','fontsize',13,'fontweight','bold');
energy = 0; %times 10
plot([itransition + 0.5 itransition + 1],[energy energy],'b','LineWidth',5);
text(itransition+0.75,energy+0.5,[num2str(energy,'%.2f'),'\ ($\times 10$)'], ...
    'horizontalalignment','center','fontsize',13,'fontweight','bold');
energy = 5.5754; 
plot([itransition + 0.5 itransition + 1],[energy energy],'b','LineWidth',5);
text(itransition+0.75,energy+0.5,['$E_{max} \ = \ $',num2str(energy,'%.2f')], ...
    'horizontalalignment','center','fontsize',13,'fontweight','bold');

text(itransition+0.75, 9, '4 e$^-$', ...
    'horizontalalignment','center','fontsize',14,'fontweight','bold','Color','b');
t1 = text(itransition+0.75,3,'...','fontsize',18,'fontweight','bold','Color','b');
t1.Rotation = 90;
t1 = text(itransition+0.75,-1.5,'...','fontsize',18,'fontweight','bold','Color','b');
t1.Rotation = 90;

%plot for 8 electrons
itransition =   2;
energy = -7.6948;
plot([itransition + 0.5 itransition + 1],[energy energy],'r','LineWidth',5);
text(itransition+0.75,energy-0.6,['$E_g \ = \ $',num2str(energy,'%.2f')], ...
    'horizontalalignment','center','fontsize',13,'fontweight','bold');
energy = -7.1381;%times 3
plot([itransition + 0.5 itransition + 1],[energy energy],'r','LineWidth',5);
text(itransition+0.75,energy+0.5,[num2str(energy,'%.2f'),'\ ($\times 3$)'], ...
    'horizontalalignment','center','fontsize',13,'fontweight','bold');
energy = 11.6948; 
plot([itransition + 0.5 itransition + 1],[energy energy],'r','LineWidth',5);
text(itransition+0.75,energy-0.6,['$E_{max} \ = \ $',num2str(energy,'%.2f')], ...
    'horizontalalignment','center','fontsize',13,'fontweight','bold');
text(itransition+0.75, 9, '8 e$^-$', ...
    'horizontalalignment','center','fontsize',14,'fontweight','bold','Color','r');
t1 = text(itransition+0.75,3,'...','fontsize',18,'fontweight','bold','Color','r');
t1.Rotation = 90;

%%


function [neg,newBasis, isZero] = applyOperator(basis, pos, isAnihilate)
    neg = 1;
    newBasis = 0;

    if(isAnihilate == 1)
        if(bitget(basis,pos) == 1)
            isZero = 0;
            newBasis = bitset(basis,pos, 0);
            neg = 1;
            if(pos > 1 && mod(sum(bitget(basis,1:(pos-1))),2) == 1) %bitAnd is probably faster
                neg = -1;
            end
        else
            isZero = 1;
        end
    else % Create
        if(bitget(basis,pos) == 0)
            isZero = 0;
            newBasis = bitset(basis,pos);
            neg = 1;
            if(pos > 1 && mod(sum(bitget(basis,1:(pos-1))),2) == 1) %bitAnd is probably faster
                neg = -1;
            end
        else
            isZero = 1;
        end
    end    
end


function [basis] = genCombo(n,k)
    A = unique(perms([zeros(1,n-k) ones(1,k)]),'rows'); %  not good for larger number since using permutations (factorial)
    % Now transform to bits
    powersof2 = 2.^((n-1):-1:0);
    basis = uint32(A*transpose(powersof2));
end

