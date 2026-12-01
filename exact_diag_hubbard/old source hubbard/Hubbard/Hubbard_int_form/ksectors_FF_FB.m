set(groot,'defaultAxesTickLabelInterpreter','latex');
set(groot,'defaultLegendInterpreter','latex');
set(groot,'defaultTextInterpreter','latex');    
    %%
    kx = 3; % 1
    ky = 4;  %12;
    ki = 0;
    n_elec = 4;
    n_energys = 8;
   
    
    % k_point = zeros (kx*ky,2);
    for k1=1:kx
        for k2=1:ky
            ki = ki+1;
            k_point(ki,:) = [k1,k2]-[1,1];
            k_n(k1,k2) = ki;
        end
    end
    
    %% build the struct k1d to store the data:
    %  svec:binary states; n: index of k-sectors; kvec: total momenta
    nk = ki;
    
    % kpts = linspace(-0.5, 0.5, nk+1)
    
    kindx = 1:nk;
    
    C = nchoosek(kindx,n_elec);
    
    for ji=1:nk
        k1d(ji).kvec=k_point(ji,:);
        k1d(ji).svec=[];
        k1d(ji).n=0;
    end
    
    for i=1:length(C)
        k_comb = [0 0];
    
        for ei = 1:n_elec
            k_comb = k_comb+ k_point(C(i,ei),:);
        end
        k_comb = mod(k_comb,[kx,ky])+[1,1];
        kone = k_n(k_comb(1),k_comb(2));
    
        vec0 = zeros(nk,1);
        vec0(C(i,:)) = 1;
        k1d(kone).svec = [k1d(kone).svec ; vec0'];
        k1d(kone).n = k1d(kone).n  +1;
    end
    %%
t2 = 1;
t1 = 12* t2  * sqrt(3/43);
phi = acos(3*sqrt(3/43));
lattice = 1; 
e = 1;
l =1;


    eige = zeros(nk,n_energys);
    tic
   for ksec = 1:nk
 %ksec = 1;
    
        a = k1d(ksec).svec;
        ham = zeros(length(a));
        for i1=1:nk
            for i2=1:nk
                for i3=1:nk
                    for i4=1:nk
                        kc1 = mod(k_point(i1,:)+k_point(i2,:),[kx,ky]);
                        kc2 = mod(k_point(i3,:)+k_point(i4,:),[kx,ky]);
                        if kc1 ~= kc2 % conservation of momentum
                            % disp([k1,k2])
                            continue
                        end
                        %c^dag_i1 c_i3 c^dag_i2 c^i4
                        dk = k_point(i1,:)-k_point(i4,:);
                        dk = mod(dk,[kx,ky]);
                        q1=sum(dk.^2);
                                              
                        if q1 > 0
                            %form factor and potential
                               % Mu_k1qMu = FormFactor(k_point(i1,1),k_point(i1,2), dk(1,1),dk(1,2),t1,t2,phi,lattice);
                               % Mu_k2qMu = FormFactor(k_point(i4,1),k_point(i4,2),-dk(1,1),-dk(1,2),t1,t2,phi,lattice);
                               % Mu_k1qMu = FormFactor_numeric(k_point(i1,1),k_point(i1,2), dk(1,1),dk(1,2),t1,t2,phi,lattice);
                               % Mu_k2qMu = FormFactor_numeric(k_point(i4,1),k_point(i4,2),-dk(1,1),-dk(1,2),t1,t2,phi,lattice);
                                %q1 = Mu_k1qMu * Mu_k2qMu / q1;
                                 q1 = 1/ q1;%Coulomb
                                 %q1 = Mu_k1qMu * Mu_k2qMu * 2 * pi  * e * e * exp(-l*sqrt(q1)) * 1/sqrt(q1);%Zhang-Das Sarma
                                
                            for si=1:length(a)
                                sgn_s = 1;
                                new_state = a(si,:);
                                % if (new_state(i4)==1)&&(new_state(i2)==0||i2==i4)
                                [sgn,new_state] = cop_i (i4,new_state,0); sgn_s=sgn*sgn_s;
                                if sgn_s == 0
                                    continue;
                                end
                                [sgn,new_state] = cop_i (i2,new_state,1); sgn_s=sgn*sgn_s;
                                if sgn_s == 0
                                    continue;
                                end

                                % if (new_state(i3)==1)&&(new_state(i1)==0||i3==i1)
                                [sgn,new_state] = cop_i (i3,new_state,0); sgn_s=sgn*sgn_s;
                                if sgn_s == 0
                                    continue;
                                end

                                [sgn,new_state] = cop_i (i1,new_state,1); sgn_s=sgn*sgn_s;
                                if sgn_s == 0
                                    continue;
                                end

                                %     end
                                % end
                                [~, idx]=ismember(new_state,a,'rows');
                                if idx ~=0 && si ~= idx                              
                                        ham(si,idx) =ham(si,idx)+ q1;
                                end
                            end
                        end
                    end
                end
            end
        end

        %the diagonal energy (flat band)
        % for si = 1:length(a)
        %     x = k_point(logical(a(si,:)),:);
        %     ham(si, si) = sum(energy_HON_SQR(x(:,1),x(:,2),t1,t2,phi,lattice));
        % end

        ham= ham + (ham');
        [evs,egs] = eig(ham);
        egs =sort( diag(egs) );
        eige(ksec,:) = egs(1:n_energys);
   end  % end for all K sectors
   toc

    %% 
    figure
hold on;
for i = 1:kx*ky
plot([i-0.25, i+0.25],[eige(i,1), eige(i,1)],'k+-','LineWidth',3);
plot([i-0.25 ,i+0.25],[eige(i,2), eige(i,2)],'b-','LineWidth',3);
plot([i-0.25 ,i+0.25],[eige(i,3),eige(i,3)],'r-','LineWidth',3);
end
set(gca,'ydir','normal');
xlabel('Momentum sector' )
ylabel('Energy')
set(gca,'fontsize',14);
set(gca, 'Xtick',1:nk)
title(['Three lowest levels of energy for each sector,' ,newline,'using Coulomb for the flatband model'],'FontSize',15)
box on;
xticklabels({num2str(k_point)})
xtickangle(45)
legend('First level','Second level','Third level')
    %%
    
    function [sgn, state2] = cop_i(i,vec,creation)
    % elementary fermion operator
    % creation =1: creation; creation=0: annihilation;
    nferms = sum(vec(1:i-1));
    sgn = (-1)^nferms;
    if vec(i) == creation
        sgn=0;
    end
    state2=vec;
    state2(i) = creation;
    
    end

