function [B0,B1,B2,B3,Bnorm] = B_hon_sqr(kx,ky,t1,t2,phi,lattice)
%lattice = 1 honey, lattice = 0 square

if lattice
ax = [0 , sqrt(3)/2, -sqrt(3)/2];
ay = [-1, 0.5 , 0.5];

bx = [sqrt(3), -sqrt(3)/2, -sqrt(3)/2];
by = [0, 3/2, -3/2];  
            B0 = 2*t2*cos(phi) * ( cos(ky * by(1) + kx * bx(1)) + cos(ky * by(2) + kx * bx(2)) + cos(ky * by(3) + kx * bx(3)) );
            B1 = t1 * ( cos(ky * ay(1) + kx * ax(1)) + cos(ky * ay(2) + kx * ax(2)) + cos(ky * ay(3) + kx * ax(3)));
            B2 = t1 * ( sin(ky * ay(1) + kx * ax(1)) + sin(ky * ay(2) + kx * ax(2)) + sin(ky * ay(3) + kx * ax(3)));     
            B3 = -2*t2 * sin(phi) * (sin(ky * by(1) + kx * bx(1)) + sin(ky * by(2) + kx * bx(2)) + sin(ky * by(3) + kx * bx(3)));
else
        B0 = 0;
        B1 = sqrt(2) * t1 * (cos(kx * 1/sqrt(2)) +  cos(ky * 1/sqrt(2)) );
        B2 = sqrt(2) * t1 * (cos(kx * 1/sqrt(2)) -  cos(ky * 1/sqrt(2)) );
        B3 = 2 * t2 * (cos(kx * 1/sqrt(2)  + ky * 1/sqrt(2)) - cos(kx * 1/sqrt(2)  - ky * 1/sqrt(2)) );


end

Bnorm = sqrt(B1.*B1 + B2.*B2 + B3.*B3);
end