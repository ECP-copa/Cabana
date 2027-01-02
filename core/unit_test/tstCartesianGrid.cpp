/****************************************************************************
 * Copyright (c) 2018-2023 by the Cabana authors                            *
 * All rights reserved.                                                     *
 *                                                                          *
 * This file is part of the Cabana library. Cabana is distributed under a   *
 * BSD 3-clause license. For the licensing terms see the LICENSE file in    *
 * the top-level directory.                                                 *
 *                                                                          *
 * SPDX-License-Identifier: BSD-3-Clause                                    *
 ****************************************************************************/

#include <impl/Cabana_CartesianGrid.hpp>

#include <gtest/gtest.h>

//---------------------------------------------------------------------------//
// TESTS
//---------------------------------------------------------------------------//
namespace Test
{

TEST( CartesianGrid, 3d )
{
    double min[3] = { -1.0, -0.5, -0.6 };
    double max[3] = { 2.5, 1.5, 1.9 };
    double delta[3] = { 0.5, 0.125, 0.25 };

    Cabana::Impl::CartesianGrid<double> grid( min[0], min[1], min[2], max[0],
                                              max[1], max[2], delta[0],
                                              delta[1], delta[2] );

    int nx, ny, nz;
    grid.numCells( nx, ny, nz );
    EXPECT_EQ( nx, 7 );
    EXPECT_EQ( ny, 16 );
    EXPECT_EQ( nz, 10 );
    auto total = grid.totalNumCells();
    EXPECT_EQ( total, nx * ny * nz );

    double xp = -0.9;
    double yp = 1.4;
    double zp = 0.1;
    int ic, jc, kc;
    grid.locatePoint( xp, yp, zp, ic, jc, kc );
    EXPECT_EQ( ic, 0 );
    EXPECT_EQ( jc, 15 );
    EXPECT_EQ( kc, 2 );

    double min_dist = grid.minDistanceToPoint( xp, yp, zp, ic, jc, kc );
    EXPECT_DOUBLE_EQ( min_dist, 0.0 );

    xp = 2.5;
    yp = 1.5;
    zp = 1.9;
    grid.locatePoint( xp, yp, zp, ic, jc, kc );
    EXPECT_EQ( ic, 6 );
    EXPECT_EQ( jc, 15 );
    EXPECT_EQ( kc, 9 );
}

TEST( CartesianGrid, 2d )
{
    double min[2] = { -1.0, -0.5 };
    double max[2] = { 2.5, 1.5 };
    double delta[2] = { 0.5, 0.125 };

    Cabana::Impl::CartesianGrid<double, 2> grid( min, max, delta );

    int nx, ny;
    grid.numCells( nx, ny );
    EXPECT_EQ( nx, 7 );
    EXPECT_EQ( ny, 16 );
    auto total = grid.totalNumCells();
    EXPECT_EQ( total, nx * ny );

    Kokkos::Array<double, 2> xp = { -0.9, 1.4 };
    Kokkos::Array<int, 2> ic;
    grid.locatePoint( xp, ic );
    EXPECT_EQ( ic[0], 0 );
    EXPECT_EQ( ic[1], 15 );

    double min_dist = grid.minDistanceToPoint( xp, ic );
    EXPECT_DOUBLE_EQ( min_dist, 0.0 );

    xp[0] = 2.5;
    xp[1] = 1.5;
    grid.locatePoint( xp, ic );
    EXPECT_EQ( ic[0], 6 );
    EXPECT_EQ( ic[1], 15 );
}

TEST( CartesianGrid, ijkBinIndex3d )
{
    const int shapes[][3] = { { 7, 16, 10 }, { 17, 13, 19 }, { 8, 8, 8 },
                              { 1, 1, 1 },   { 1, 7, 1 },    { 7, 1, 1 },
                              { 1, 1, 7 } };
    for ( const auto& sh : shapes )
    {
        double min[3] = { 0.0, 0.0, 0.0 };
        double max[3] = { static_cast<double>( sh[0] ),
                          static_cast<double>( sh[1] ),
                          static_cast<double>( sh[2] ) };
        double delta[3] = { 1.0, 1.0, 1.0 };
        Cabana::Impl::CartesianGrid<double, 3> grid( min, max, delta );

        const int total = sh[0] * sh[1] * sh[2];
        for ( int c = 0; c < total; ++c )
        {
            int i = -1, j = -1, k = -1;
            grid.ijkBinIndex( c, i, j, k );
            EXPECT_EQ( i, c / ( sh[1] * sh[2] ) );
            EXPECT_EQ( j, ( c / sh[2] ) % sh[1] );
            EXPECT_EQ( k, c % sh[2] );
            EXPECT_EQ( grid.cardinalCellIndex( i, j, k ), c );
        }
    }
}

TEST( CartesianGrid, ijkBinIndex2d )
{
    const int shapes[][2] = { { 7, 16 }, { 17, 13 }, { 8, 8 },
                              { 1, 1 },  { 1, 9 },   { 9, 1 } };
    for ( const auto& sh : shapes )
    {
        double min[2] = { 0.0, 0.0 };
        double max[2] = { static_cast<double>( sh[0] ),
                          static_cast<double>( sh[1] ) };
        double delta[2] = { 1.0, 1.0 };
        Cabana::Impl::CartesianGrid<double, 2> grid( min, max, delta );

        const int total = sh[0] * sh[1];
        for ( int c = 0; c < total; ++c )
        {
            int i = -1, j = -1;
            grid.ijkBinIndex( c, i, j );
            EXPECT_EQ( i, c / sh[1] );
            EXPECT_EQ( j, c % sh[1] );
            EXPECT_EQ( grid.cardinalCellIndex( i, j ), c );
        }
    }
}

} // end namespace Test
