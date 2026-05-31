#include "procimagem.h"
using namespace cv;
using namespace std;

Mat_<uchar> mediana(Mat_<uchar> a)
{
    Mat_<uchar> b(a.rows, a.cols);
    vector<int> v;
    for (int l = 0; l < b.rows; l++)
        for (int c = 0; c < b.cols; c++)
        {
            v.resize(0);
            for (int l2 = -4; l2 <= 4; l2++)
                for (int c2 = -4; c2 <= 4; c2++)
                {
                    int l3 = l + l2;
                    int c3 = c + c2;
                    if (l3 < 0)
                        l3 = -l3;
                    if (a.rows <= l3)
                        l3 = a.rows - (l3 - a.rows + 2);
                    if (c3 < 0)
                        c3 = -c3;
                    if (a.cols <= c3)
                        c3 = a.cols - (c3 - a.cols + 2);
                    v.push_back(a(l3, c3));
                }
            // vector<int>::iterator meio=v.begin()+v.size()/2; // Ou
            auto meio = v.begin() + v.size() / 2;
            nth_element(v.begin(), meio, v.end());
            b(l, c) = *meio;
        }
    return b;
}

int main()
{
    Mat_<uchar> ax = imread("janei.pgm", 0);
    Mat_<uchar> ay = imread("janei-1.pgm", 0);
    Mat_<uchar> qx = imread("julho.pgm", 0);
    if (ax.size() != ay.size())
        erro("Erro dimensao");
    Mat_<uchar> qp(qx.rows, qx.cols);
    Mat_<float> features(ax.rows * ax.cols, 9);
    Mat_<int> saidas(ax.rows * ax.cols, 1);
    int i = 0;
    for (int l = 0; l < ax.rows; l++) {
        for (int c = 0; c < ax.cols; c++) {
            int f = 0;
            for (int dl = -1; dl <= 1; dl++) {
                for (int dc = -1; dc <= 1; dc++) {
                    int vl = l + dl;
                    int vc = c + dc;
                    if (vl < 0) vl = 0; if (vl >= ax.rows) vl = ax.rows - 1;
                    if (vc < 0) vc = 0; if (vc >= ax.cols) vc = ax.cols - 1;
                    features(i, f) = ax(vl, vc) / 255.0;
                    f++;
                }
            }
            saidas(i) = ay(l, c);
            i++;
        }
    }
    flann::Index ind(features, flann::KDTreeIndexParams(4));
    Mat_<float> query(1, 9);
    vector<int> indices(1);
    vector<float> dists(1);
    for (int l = 0; l < qp.rows; l++) {
        for (int c = 0; c < qp.cols; c++) {
            int f = 0;
            for (int dl = -1; dl <= 1; dl++) {
                for (int dc = -1; dc <= 1; dc++) {
                    int vl = l + dl;
                    int vc = c + dc;
                    if (vl < 0) vl = 0; if (vl >= qx.rows) vl = qx.rows - 1;
                    if (vc < 0) vc = 0; if (vc >= qx.cols) vc = qx.cols - 1;
                    query(0, f) = qx(vl, vc) / 255.0;
                    f++;
                }
            }
            ind.knnSearch(query, indices, dists, 1, flann::SearchParams(0));
            qp(l, c) = saidas(indices[0]);
        }
    }
    imwrite("julho-p1.pgm", qp);

    Mat_<uchar> a = imread("julho-p1.pgm", 0);
    Mat_<uchar> b = mediana(a);

    imwrite("mediana.pgm", b);

    Mat_<Vec3b> imagem_final = imread("julho.pgm", 1);

    for (int l = 0; l < imagem_final.rows; l++) {
        for (int c = 0; c < imagem_final.cols; c++) {
            if (b(l, c) < 128) {
                imagem_final(l, c)[2] = 255; 
            }
        }
    }

    imwrite("julho-c1.png", imagem_final);
}