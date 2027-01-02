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

/*!
  \file Cabana_LinkedCellList.hpp
  \brief Linked cell list binning (spatial sorting) and neighbor iteration.
*/
#ifndef CABANA_LINKEDCELLLIST_HPP
#define CABANA_LINKEDCELLLIST_HPP

#include <Cabana_NeighborList.hpp>
#include <Cabana_Slice.hpp>
#include <Cabana_Sort.hpp>
#include <Cabana_Utils.hpp>
#include <impl/Cabana_CartesianGrid.hpp>

#include <Kokkos_Core.hpp>
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <Kokkos_ScatterView.hpp>

#include <cassert>

namespace Cabana
{
//---------------------------------------------------------------------------//
//! Stencil of cells surrounding each cell.

template <class Scalar, std::size_t NumSpaceDim = 3>
struct LinkedCellStencil
{
    //! Spatial dimension.
    static constexpr std::size_t num_space_dim = NumSpaceDim;

    //! Background grid.
    Impl::CartesianGrid<Scalar, num_space_dim> grid;
    //! Maximum cells per dimension.
    int max_cells_dir;
    //! Maximum total cells.
    int max_cells;
    //! Range of cells to search based on cutoff.
    int cell_range;

    //! Default Constructor
    LinkedCellStencil() = default;

    //! Array Constructor
    template <class ArrayType>
    LinkedCellStencil( const Scalar neighborhood_radius,
                       const Scalar cell_size_ratio, const ArrayType& grid_min,
                       const ArrayType& grid_max )
    {
        Scalar dx = neighborhood_radius * cell_size_ratio;
        grid = Impl::CartesianGrid<Scalar, num_space_dim>( grid_min, grid_max,
                                                           dx );
        cell_range = std::ceil( 1 / cell_size_ratio );
        max_cells_dir = 2 * cell_range + 1;
        max_cells = max_cells_dir * max_cells_dir * max_cells_dir;
    }

    //! Constructor
    LinkedCellStencil( const Scalar neighborhood_radius,
                       const Scalar cell_size_ratio,
                       const Scalar grid_min[num_space_dim],
                       const Scalar grid_max[num_space_dim] )
    {
        Scalar dx = neighborhood_radius * cell_size_ratio;
        grid = Impl::CartesianGrid<Scalar, num_space_dim>( grid_min, grid_max,
                                                           dx );
        cell_range = std::ceil( 1 / cell_size_ratio );
        max_cells_dir = 2 * cell_range + 1;
        max_cells = max_cells_dir * max_cells_dir * max_cells_dir;
    }

    //! Given a cell, get the index bounds of the cell stencil.
    template <std::size_t NSD = num_space_dim>
    KOKKOS_INLINE_FUNCTION std::enable_if_t<3 == NSD, void>
    getCells( const int cell, int& imin, int& imax, int& jmin, int& jmax,
              int& kmin, int& kmax ) const
    {
        int i, j, k;
        grid.ijkBinIndex( cell, i, j, k );

        kmin = ( k - cell_range > 0 ) ? k - cell_range : 0;
        kmax = ( k + cell_range + 1 < grid._nx[2] ) ? k + cell_range + 1
                                                    : grid._nx[2];

        jmin = ( j - cell_range > 0 ) ? j - cell_range : 0;
        jmax = ( j + cell_range + 1 < grid._nx[1] ) ? j + cell_range + 1
                                                    : grid._nx[1];

        imin = ( i - cell_range > 0 ) ? i - cell_range : 0;
        imax = ( i + cell_range + 1 < grid._nx[0] ) ? i + cell_range + 1
                                                    : grid._nx[0];
    }

    //! Given a cell, get the index bounds of the cell stencil.
    KOKKOS_INLINE_FUNCTION void
    getCells( const int cell, Kokkos::Array<int, num_space_dim>& min,
              Kokkos::Array<int, num_space_dim>& max ) const
    {
        Kokkos::Array<int, num_space_dim> ijk;
        grid.ijkBinIndex( cell, ijk );

        for ( std::size_t d = 0; d < num_space_dim; ++d )
        {
            min[d] = ( ijk[d] - cell_range > 0 ) ? ijk[d] - cell_range : 0;
            max[d] = ( ijk[d] + cell_range + 1 < grid._nx[d] )
                         ? ijk[d] + cell_range + 1
                         : grid._nx[d];
        }
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief Data describing the bin sizes and offsets resulting from a binning
  operation on a 3d regular Cartesian grid.
  \note Defaults to double precision for backwards compatibility.
*/
template <class MemorySpace, class Scalar = double, std::size_t NumSpaceDim = 3>
class LinkedCellList
{
  public:
    //! Kokkos memory space.
    using memory_space = MemorySpace;
    static_assert( Kokkos::is_memory_space<MemorySpace>() );

    //! Default execution space.
    using execution_space = typename memory_space::execution_space;
    //! Memory space size type.
    using size_type = typename memory_space::size_type;

    //! Binning view type.
    using CountView = Kokkos::View<int*, memory_space>;
    //! Offset view type.
    using OffsetView = Kokkos::View<size_type*, memory_space>;
    //! Stencil type.
    using stencil_type = LinkedCellStencil<Scalar, NumSpaceDim>;

    //! Spatial dimension.
    static constexpr std::size_t num_space_dim = NumSpaceDim;

    /*!
      \brief Default constructor.
    */
    LinkedCellList() = default;

    /*!
      \brief Simple constructor

      \tparam PositionType Type for positions.

      \param positions Particle positions.
      \param grid_delta Grid sizes in each cardinal direction.
      \param grid_min Grid minimum value in each direction.
      \param grid_max Grid maximum value in each direction.
    */
    template <class PositionType,
              template <class, std::size_t, class...> class ArrayType,
              class... Args>
    LinkedCellList(
        PositionType positions,
#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_4
        const ArrayType<Scalar, num_space_dim, Args...> grid_delta,
        const ArrayType<Scalar, num_space_dim, Args...> grid_min,
        const ArrayType<Scalar, num_space_dim, Args...> grid_max,
#else
        const ArrayType<Scalar, num_space_dim> grid_delta,
        const ArrayType<Scalar, num_space_dim> grid_min,
        const ArrayType<Scalar, num_space_dim> grid_max,
#endif
        typename std::enable_if<( is_slice<PositionType>::value ||
                                  Kokkos::is_view<PositionType>::value ),
                                int>::type* = 0 )
        : _begin( 0 )
        , _end( size( positions ) )
        , _grid( grid_min, grid_max, grid_delta )
        , _cell_stencil( grid_delta[0], 1.0, grid_min, grid_max )
        , _sorted( false )
    {
        std::size_t np = size( positions );
        allocate( totalBins(), np );
        build( positions, 0, np );
    }

    /*!
      \brief Partial range constructor

      \tparam PositionType Type for positions.

      \param positions Particle positions.
      \param begin The beginning index of particles to bin or find neighbors
      for. Particles outside this range will NOT be considered as candidate
      neighbors.
      \param end The end index of particles to bin or find neighbors
      for. Particles outside this range will NOT be considered as candidate
      neighbors.
      \param grid_delta Grid sizes in each cardinal direction.
      \param grid_min Grid minimum value in each direction.
      \param grid_max Grid maximum value in each direction.
    */
    template <class PositionType,
              template <class, std::size_t, class...> class ArrayType,
              class... Args>
    LinkedCellList(
        PositionType positions, const std::size_t begin, const std::size_t end,
#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_4
        const ArrayType<Scalar, num_space_dim, Args...> grid_delta,
        const ArrayType<Scalar, num_space_dim, Args...> grid_min,
        const ArrayType<Scalar, num_space_dim, Args...> grid_max,
#else
        const ArrayType<Scalar, num_space_dim> grid_delta,
        const ArrayType<Scalar, num_space_dim> grid_min,
        const ArrayType<Scalar, num_space_dim> grid_max,
#endif
        typename std::enable_if<( is_slice<PositionType>::value ||
                                  Kokkos::is_view<PositionType>::value ),
                                int>::type* = 0 )
        : _begin( begin )
        , _end( end )
        , _grid( grid_min, grid_max, grid_delta )
        , _cell_stencil( grid_delta[0], 1.0, grid_min, grid_max )
        , _sorted( false )
    {
        allocate( totalBins(), end - begin );
        build( positions, begin, end );
    }

    /*!
      \brief Explicit stencil constructor

      \tparam PositionType Type for positions.

      \param positions Particle positions.
      \param grid_delta Grid sizes in each cardinal direction.
      \param grid_min Grid minimum value in each direction.
      \param grid_max Grid maximum value in each direction.
      \param neighborhood_radius Radius for neighbors.
      \param cell_size_ratio Ratio of the cell size to the neighborhood size.
    */
    template <class PositionType,
              template <class, std::size_t, class...> class ArrayType,
              class... Args>
    LinkedCellList(
        PositionType positions,
#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_4
        const ArrayType<Scalar, num_space_dim, Args...> grid_delta,
        const ArrayType<Scalar, num_space_dim, Args...> grid_min,
        const ArrayType<Scalar, num_space_dim, Args...> grid_max,
#else
        const ArrayType<Scalar, num_space_dim> grid_delta,
        const ArrayType<Scalar, num_space_dim> grid_min,
        const ArrayType<Scalar, num_space_dim> grid_max,
#endif
        const Scalar neighborhood_radius, const Scalar cell_size_ratio = 1,
        typename std::enable_if<( is_slice<PositionType>::value ||
                                  Kokkos::is_view<PositionType>::value ),
                                int>::type* = 0 )
        : _begin( 0 )
        , _end( size( positions ) )
        , _grid( grid_min, grid_max, grid_delta )
        , _cell_stencil( neighborhood_radius, cell_size_ratio, grid_min,
                         grid_max )
        , _sorted( false )
    {
        std::size_t np = size( positions );
        allocate( totalBins(), np );
        build( positions, 0, np );
    }

    /*!
      \brief Explicit stencil and partial range constructor

      \tparam PositionType Type for positions.

      \param positions Particle positions.
      \param begin The beginning index of particles to bin or find neighbors
      for. Particles outside this range will NOT be considered as candidate
      neighbors.
      \param end The end index of particles to bin or find neighbors
      for. Particles outside this range will NOT be considered as candidate
      neighbors.
      \param grid_delta Grid sizes in each cardinal direction.
      \param grid_min Grid minimum value in each direction.
      \param grid_max Grid maximum value in each direction.
      \param neighborhood_radius Radius for neighbors.
      \param cell_size_ratio Ratio of the cell size to the neighborhood size.
    */
    template <class PositionType,
              template <class, std::size_t, class...> class ArrayType,
              class... Args>
    LinkedCellList(
        PositionType positions, const std::size_t begin, const std::size_t end,
#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_4
        const ArrayType<Scalar, num_space_dim, Args...> grid_delta,
        const ArrayType<Scalar, num_space_dim, Args...> grid_min,
        const ArrayType<Scalar, num_space_dim, Args...> grid_max,
#else
        const ArrayType<Scalar, num_space_dim> grid_delta,
        const ArrayType<Scalar, num_space_dim> grid_min,
        const ArrayType<Scalar, num_space_dim> grid_max,
#endif
        const Scalar neighborhood_radius, const Scalar cell_size_ratio = 1,
        typename std::enable_if<( is_slice<PositionType>::value ||
                                  Kokkos::is_view<PositionType>::value ),
                                int>::type* = 0 )
        : _begin( begin )
        , _end( end )
        , _grid( grid_min, grid_max, grid_delta )
        , _cell_stencil( neighborhood_radius, cell_size_ratio, grid_min,
                         grid_max )
        , _sorted( false )
    {
        allocate( totalBins(), end - begin );
        build( positions, begin, end );
    }

    /*!
      \brief Simple constructor

      \tparam PositionType Type for positions.

      \param positions Particle positions.
      \param grid_delta Grid sizes in each cardinal direction.
      \param grid_min Grid minimum value in each direction.
      \param grid_max Grid maximum value in each direction.
    */
    template <class PositionType>
    LinkedCellList(
        PositionType positions, const Scalar grid_delta[num_space_dim],
        const Scalar grid_min[num_space_dim],
        const Scalar grid_max[num_space_dim],
        typename std::enable_if<( is_slice<PositionType>::value ||
                                  Kokkos::is_view<PositionType>::value ),
                                int>::type* = 0 )
        : _begin( 0 )
        , _end( size( positions ) )
        , _grid( grid_min, grid_max, grid_delta )
        , _cell_stencil( grid_delta[0], 1.0, grid_min, grid_max )
        , _sorted( false )
    {
        std::size_t np = size( positions );
        allocate( totalBins(), np );
        build( positions, 0, np );
    }

    /*!
      \brief Partial range constructor

      \tparam PositionType Type for positions.

      \param positions Particle positions.
      \param begin The beginning index of particles to bin or find neighbors
      for. Particles outside this range will NOT be considered as candidate
      neighbors.
      \param end The end index of particles to bin or find neighbors
      for. Particles outside this range will NOT be considered as candidate
      neighbors.
      \param grid_delta Grid sizes in each cardinal direction.
      \param grid_min Grid minimum value in each direction.
      \param grid_max Grid maximum value in each direction.
    */
    template <class PositionType>
    LinkedCellList(
        PositionType positions, const std::size_t begin, const std::size_t end,
        const Scalar grid_delta[num_space_dim],
        const Scalar grid_min[num_space_dim],
        const Scalar grid_max[num_space_dim],
        typename std::enable_if<( is_slice<PositionType>::value ||
                                  Kokkos::is_view<PositionType>::value ),
                                int>::type* = 0 )
        : _begin( begin )
        , _end( end )
        , _grid( grid_min, grid_max, grid_delta )
        , _cell_stencil( grid_delta[0], 1.0, grid_min, grid_max )
        , _sorted( false )
    {
        allocate( totalBins(), end - begin );
        build( positions, begin, end );
    }

    /*!
      \brief Explicit stencil constructor

      \tparam PositionType Type for positions.

      \param positions Particle positions.
      \param grid_delta Grid sizes in each cardinal direction.
      \param grid_min Grid minimum value in each direction.
      \param grid_max Grid maximum value in each direction.
      \param neighborhood_radius Radius for neighbors.
      \param cell_size_ratio Ratio of the cell size to the neighborhood size.
    */
    template <class PositionType>
    LinkedCellList(
        PositionType positions, const Scalar grid_delta[num_space_dim],
        const Scalar grid_min[num_space_dim],
        const Scalar grid_max[num_space_dim], const Scalar neighborhood_radius,
        const Scalar cell_size_ratio = 1,
        typename std::enable_if<( is_slice<PositionType>::value ||
                                  Kokkos::is_view<PositionType>::value ),
                                int>::type* = 0 )
        : _begin( 0 )
        , _end( size( positions ) )
        , _grid( grid_min, grid_max, grid_delta )
        , _cell_stencil( neighborhood_radius, cell_size_ratio, grid_min,
                         grid_max )
        , _sorted( false )
    {
        std::size_t np = size( positions );
        allocate( totalBins(), np );
        build( positions, 0, np );
    }

    /*!
      \brief Explicit stencil and partial range constructor

      \tparam PositionType Type for positions.

      \param positions Particle positions.
      \param begin The beginning index of particles to bin or find neighbors
      for. Particles outside this range will NOT be considered as candidate
      neighbors.
      \param end The end index of particles to bin or find neighbors
      for. Particles outside this range will NOT be considered as candidate
      neighbors.
      \param grid_delta Grid sizes in each cardinal direction.
      \param grid_min Grid minimum value in each direction.
      \param grid_max Grid maximum value in each direction.
      \param neighborhood_radius Radius for neighbors.
      \param cell_size_ratio Ratio of the cell size to the neighborhood size.
    */
    template <class PositionType>
    LinkedCellList(
        PositionType positions, const std::size_t begin, const std::size_t end,
        const Scalar grid_delta[num_space_dim],
        const Scalar grid_min[num_space_dim],
        const Scalar grid_max[num_space_dim], const Scalar neighborhood_radius,
        const Scalar cell_size_ratio = 1,
        typename std::enable_if<( is_slice<PositionType>::value ||
                                  Kokkos::is_view<PositionType>::value ),
                                int>::type* = 0 )
        : _begin( begin )
        , _end( end )
        , _grid( grid_min, grid_max, grid_delta )
        , _cell_stencil( neighborhood_radius, cell_size_ratio, grid_min,
                         grid_max )
        , _sorted( false )
    {
        allocate( totalBins(), end - begin );
        build( positions, begin, end );
    }

    //! Number of binned particles.
    KOKKOS_INLINE_FUNCTION
    int numParticles() const { return _permutes.extent( 0 ); }

    //! Beginning of binned range.
    KOKKOS_INLINE_FUNCTION
    std::size_t getParticleBegin() const { return _begin; }

    //! End of binned range.
    KOKKOS_INLINE_FUNCTION
    std::size_t getParticleEnd() const { return _end; }

    /*!
      \brief Get the total number of bins.
      \return the total number of bins.
    */
    KOKKOS_INLINE_FUNCTION
    int totalBins() const { return _grid.totalNumCells(); }

    /*!
      \brief Get the number of bins in a given dimension.
      \param dim The dimension to get the number of bins for.
      \return The number of bins.
    */
    KOKKOS_INLINE_FUNCTION
    int numBin( const int dim ) const { return _grid.numBin( dim ); }

    /*!
      \brief Given the ijk index of a bin get its cardinal index.
      \param i The i bin index (x).
      \param j The j bin index (y).
      \param k The k bin index (z).
      \return The cardinal bin index.

      Note that the Kokkos sort orders the bins such that the i index moves
      the slowest and the k index mvoes the fastest.
    */
    template <std::size_t NSD = num_space_dim>
    KOKKOS_INLINE_FUNCTION std::enable_if_t<3 == NSD, size_type>
    cardinalBinIndex( const int i, const int j, const int k ) const
    {
        return _grid.cardinalCellIndex( i, j, k );
    }

    /*!
      \brief Given the ijk index of a bin get its cardinal index.
      \param ijk The bin indices in (x,y,z).
      \return The cardinal bin index.

      Note that the Kokkos sort orders the bins such that the i index moves
      the slowest and the k index mvoes the fastest.
    */
    KOKKOS_INLINE_FUNCTION
    size_type
    cardinalBinIndex( const Kokkos::Array<int, num_space_dim>& ijk ) const
    {
        return _grid.cardinalCellIndex( ijk );
    }

    /*!
      \brief Given the cardinal index of a bin get its ijk indices.
      \param cardinal The cardinal bin index.
      \param i The i bin index (x).
      \param j The j bin index (y).
      \param k The k bin index (z).

      Note that the Kokkos sort orders the bins such that the i index moves
      the slowest and the k index mvoes the fastest.
    */
    KOKKOS_INLINE_FUNCTION
    void ijkBinIndex( const int cardinal, int& i, int& j, int& k ) const
    {
        _grid.ijkBinIndex( cardinal, i, j, k );
    }

    /*!
      \brief Given the cardinal index of a bin get its ijk indices.
      \param cardinal The cardinal bin index.
      \param ijk The bin indices in (x,y,z).

      Note that the Kokkos sort orders the bins such that the i index moves
      the slowest and the k index mvoes the fastest.
    */
    KOKKOS_INLINE_FUNCTION
    void ijkBinIndex( const int cardinal,
                      Kokkos::Array<int, num_space_dim>& ijk ) const
    {
        _grid.ijkBinIndex( cardinal, ijk );
    }

    /*!
      \brief Given a bin get the number of particles it contains.
      \param ijk The bin indices in (x,y,z).
      \return The number of particles in the bin.
    */
    KOKKOS_INLINE_FUNCTION
    int binSize( const Kokkos::Array<int, num_space_dim> ijk ) const
    {
        return _bin_data.binSize( cardinalBinIndex( ijk ) );
    }

    /*!
      \brief Given a bin get the number of particles it contains.
      \param i The i bin index (x).
      \param j The j bin index (y).
      \param k The k bin index (z).
      \return The number of particles in the bin.
    */
    KOKKOS_INLINE_FUNCTION
    int binSize( const int i, const int j, const int k ) const
    {
        return _bin_data.binSize( cardinalBinIndex( i, j, k ) );
    }

    /*!
      \brief Given a bin get the particle index at which it sorts.
      \param i The i bin index (x).
      \param j The j bin index (y).
      \param k The k bin index (z).
      \return The starting particle index of the bin.
    */
    KOKKOS_INLINE_FUNCTION
    size_type binOffset( const int i, const int j, const int k ) const
    {
        return _bin_data.binOffset( cardinalBinIndex( i, j, k ) );
    }

    /*!
      \brief Given a bin get the particle index at which it sorts.
      \param ijk The bin indices in (x,y,z).
      \return The starting particle index of the bin.
    */
    KOKKOS_INLINE_FUNCTION
    size_type binOffset( const Kokkos::Array<int, num_space_dim> ijk ) const
    {
        return _bin_data.binOffset( cardinalBinIndex( ijk ) );
    }

    /*!
      \brief Given a local particle id in the binned layout, get the id of the
      particle in the old (unbinned) layout.
      \param particle_id The id of the particle in the binned layout.
      \return The particle id in the old (unbinned) layout.
    */
    KOKKOS_INLINE_FUNCTION
    size_type permutation( const int particle_id ) const
    {
        return _bin_data.permutation( particle_id );
    }

    /*!
      \brief The beginning particle index binned by the linked cell list.
    */
    KOKKOS_INLINE_FUNCTION
    std::size_t rangeBegin() const { return _bin_data.rangeBegin(); }

    /*!
      \brief The ending particle index binned by the linked cell list.
    */
    KOKKOS_INLINE_FUNCTION
    std::size_t rangeEnd() const { return _bin_data.rangeEnd(); }

    /*!
      \brief Get the linked cell stencil.
      \return Cell stencil.
    */
    KOKKOS_INLINE_FUNCTION
    stencil_type cellStencil() const { return _cell_stencil; }

    /*!
      \brief Get the 1d bin data.
      \return The 1d bin data.
    */
    BinningData<MemorySpace> binningData() const { return _bin_data; }

    /*!
      \brief Build the linked cell list with a subset of particles.

      \tparam ExecutionSpace Kokkos execution space.
      \tparam PositionType Type for positions.

      \param positions Particle positions.
      \param begin The beginning index of particles to bin or find neighbors
      for. Particles outside this range will NOT be considered as candidate
      neighbors.
      \param end The end index of particles to bin or find neighbors
      for. Particles outside this range will NOT be considered as candidate
      neighbors.
    */
    template <class ExecutionSpace, class PositionType>
    void build( ExecutionSpace exec_space, PositionType positions,
                const std::size_t begin, const std::size_t end )
    {
        Kokkos::Profiling::ScopedRegion region(
            "Cabana::LinkedCellList::build" );

        static_assert( is_accessible_from<memory_space, ExecutionSpace>{}, "" );
        assert( end >= begin );
        assert( end <= size( positions ) );

        // Resize the binning data. Note that the permutation vector spans
        // only the length of begin-end;
        std::size_t ncell = totalBins();
        if ( _counts.extent( 0 ) != ncell )
        {
            Kokkos::resize( _counts, ncell );
            Kokkos::resize( _offsets, ncell );
        }
        std::size_t nparticles = end - begin;
        if ( _permutes.extent( 0 ) != nparticles )
        {
            Kokkos::resize( _permutes, nparticles );
        }
        if ( _particle_bins.extent( 0 ) != nparticles )
        {
            Kokkos::resize( _particle_bins, nparticles );
        }

        // Get local copies of class data for lambda function capture.
        auto grid = _grid;
        auto counts = _counts;
        auto offsets = _offsets;
        auto permutes = _permutes;
        auto particle_bins = _particle_bins;

        // Count and cache each particle's cardinal cell index.
        Kokkos::RangePolicy<ExecutionSpace> particle_range( begin, end );
        Kokkos::deep_copy( exec_space, _counts, 0 );
#ifdef KOKKOS_ENABLE_SERIAL
        if constexpr ( std::is_same<ExecutionSpace, Kokkos::Serial>::value )
        {
            auto cell_count = KOKKOS_LAMBDA( const std::size_t p )
            {
                Kokkos::Array<int, num_space_dim> ijk;
                Kokkos::Array<Scalar, num_space_dim> pos;
                for ( std::size_t d = 0; d < num_space_dim; ++d )
                    pos[d] = positions( p, d );
                grid.locatePoint( pos, ijk );
                const int cell_id = grid.cardinalCellIndex( ijk );
                particle_bins( p - begin ) = cell_id;
                counts( cell_id ) += 1;
            };
            Kokkos::parallel_for( "Cabana::LinkedCellList::build::cell_count",
                                  particle_range, cell_count );
            Kokkos::fence();
        }
        else
#endif
        {
            auto counts_sv =
                Kokkos::Experimental::create_scatter_view( _counts );
            auto cell_count = KOKKOS_LAMBDA( const std::size_t p )
            {
                Kokkos::Array<int, num_space_dim> ijk;
                Kokkos::Array<Scalar, num_space_dim> pos;
                for ( std::size_t d = 0; d < num_space_dim; ++d )
                    pos[d] = positions( p, d );
                grid.locatePoint( pos, ijk );
                const int cell_id = grid.cardinalCellIndex( ijk );
                particle_bins( p - begin ) = cell_id;
                auto counts_data = counts_sv.access();
                counts_data( cell_id ) += 1;
            };
            Kokkos::parallel_for( "Cabana::LinkedCellList::build::cell_count",
                                  particle_range, cell_count );
            Kokkos::fence();
            Kokkos::Experimental::contribute( _counts, counts_sv );
        }

        // Compute offsets.
        Kokkos::RangePolicy<ExecutionSpace> cell_range( 0, ncell );
        auto offset_scan = KOKKOS_LAMBDA( const std::size_t c, int& update,
                                          const bool final_pass )
        {
            if ( final_pass )
                offsets( c ) = update;
            update += counts( c );
        };
        Kokkos::parallel_scan( "Cabana::LinkedCellList::build::offset_scan",
                               cell_range, offset_scan );
        Kokkos::fence();

        // Reset counts.
        Kokkos::deep_copy( exec_space, _counts, 0 );

        // Compute the permutation vector using cached cell indices.
#ifdef KOKKOS_ENABLE_SERIAL
        if constexpr ( std::is_same<ExecutionSpace, Kokkos::Serial>::value )
        {
            auto create_permute = KOKKOS_LAMBDA( const std::size_t p )
            {
                const int cell_id = particle_bins( p - begin );
                const int c = counts( cell_id )++;
                permutes( offsets( cell_id ) + c ) = p;
            };
            Kokkos::parallel_for(
                "Cabana::LinkedCellList::build::create_permute", particle_range,
                create_permute );
        }
        else
#endif
        {
            auto create_permute = KOKKOS_LAMBDA( const std::size_t p )
            {
                const int cell_id = particle_bins( p - begin );
                const int c = Kokkos::atomic_fetch_add( &counts( cell_id ), 1 );
                permutes( offsets( cell_id ) + c ) = p;
            };
            Kokkos::parallel_for(
                "Cabana::LinkedCellList::build::create_permute", particle_range,
                create_permute );
        }
        Kokkos::fence();

        // Create the binning data.
        _bin_data = BinningData<MemorySpace>( begin, end, _counts, _offsets,
                                              _permutes );

        // Store the bin per particle (for neighbor iteration). When unsorted
        // and aligned with _begin, the counting pass already populated
        // _particle_bins( p - _begin ).
        if ( _sorted || begin != _begin )
        {
            storeParticleBins( exec_space );
        }
    }

    /*!
      \brief Build the linked cell list with a subset of particles.

      \tparam PositionType Type for positions.

      \param positions Particle positions.
      \param begin The beginning index of particles to bin or find neighbors
      for. Particles outside this range will NOT be considered as candidate
      neighbors.
      \param end The end index of particles to bin or find neighbors
      for. Particles outside this range will NOT be considered as candidate
      neighbors.
    */
    template <class PositionType>
    void build( PositionType positions, const std::size_t begin,
                const std::size_t end )
    {
        // Use the default execution space.
        build( execution_space{}, positions, begin, end );
    }

    /*!
      \brief Build the linked cell list with all particles.

      \tparam PositionType Type for positions.

      \param positions Particle positions.
    */
    template <class PositionType>
    void build( PositionType positions )
    {
        build( positions, 0, size( positions ) );
    }

    /*!
      \brief Store the bin cell index for each binned particle using the given
      execution space.
    */
    template <class ExecutionSpace>
    void storeParticleBins( ExecutionSpace )
    {
        auto bin_data = _bin_data;
        auto particle_bins = _particle_bins;
        auto begin = _begin;
        bool sorted = _sorted;
        Kokkos::parallel_for(
            "Cabana::LinkedCellList::storeBinIndices",
            Kokkos::RangePolicy<ExecutionSpace>( 0, totalBins() ),
            KOKKOS_LAMBDA( const int i ) {
                auto offset = bin_data.binOffset( i );
                auto size = bin_data.binSize( i );
                for ( std::size_t p = offset; p < offset + size; ++p )
                {
                    if ( sorted )
                    {
                        particle_bins( p ) = i;
                    }
                    else
                    {
                        particle_bins( bin_data.permutation( p ) - begin ) = i;
                    }
                }
            } );
    }

    /*!
      \brief Store the bin cell index for each binned particle.
    */
    void storeParticleBins() { storeParticleBins( execution_space{} ); }

    /*!
      \brief Get the bin cell index for each binned particle.
      \note This View only stores bins for particles which are binned.
    */
    auto getParticleBins() const { return _particle_bins; }

    /*!
      \brief Get the bin cell index of the input particle
    */
    KOKKOS_INLINE_FUNCTION
    auto getParticleBin( const int particle_index ) const
    {
        assert( particle_index >= static_cast<int>( _begin ) );
        assert( particle_index < static_cast<int>( _end ) );
        return _particle_bins( particle_index - _begin );
    }

    /*!
      \brief Determines which particles belong to bin i
      \param i the cardinal bin index of the current bin
    */
    KOKKOS_FUNCTION void operator()( const int i ) const
    {
        auto offset = _bin_data.binOffset( i );
        auto size = _bin_data.binSize( i );
        for ( size_t p = offset; p < offset + size; ++p )
        {
            if ( _sorted )
            {
                _particle_bins( p ) = i;
            }
            else
            {
                _particle_bins( permutation( p ) - _begin ) = i;
            }
        }
    }

    /*!
      \brief Updates the status of the list sorting
      \param sorted Bool that is true if the list has been sorted
    */
    void update( const bool sorted ) { _sorted = sorted; }

    /*!
      \brief Returns whether the list has been sorted or not
    */
    KOKKOS_INLINE_FUNCTION
    auto sorted() const { return _sorted; }

    /*!
      \brief Get the cell indices for the stencil about cell
    */
    template <std::size_t NSD = num_space_dim>
    KOKKOS_INLINE_FUNCTION std::enable_if_t<3 == NSD, void>
    getStencilCells( const int cell, int& imin, int& imax, int& jmin, int& jmax,
                     int& kmin, int& kmax ) const
    {
        _cell_stencil.getCells( cell, imin, imax, jmin, jmax, kmin, kmax );
    }

    /*!
      \brief Get the cell indices for the stencil about cell
    */
    KOKKOS_INLINE_FUNCTION
    void getStencilCells( const int cell,
                          Kokkos::Array<int, num_space_dim>& min,
                          Kokkos::Array<int, num_space_dim>& max ) const
    {
        _cell_stencil.getCells( cell, min, max );
    }

    /*!
      \brief Get a candidate neighbor particle at a given binned offset.
      \param offset Particle offset in the binned layout.
    */
    KOKKOS_INLINE_FUNCTION
    auto getParticle( const int offset ) const
    {
        std::size_t j;
        if ( !sorted() )
            j = permutation( offset );
        else
            j = offset + getParticleBegin();
        return j;
    }

  private:
    std::size_t _begin;
    std::size_t _end;

    // Building the linked cell.
    BinningData<MemorySpace> _bin_data;
    Impl::CartesianGrid<Scalar, num_space_dim> _grid;

    CountView _counts;
    OffsetView _offsets;
    OffsetView _permutes;

    // Iterating over the linked cell.
    stencil_type _cell_stencil;

    bool _sorted;
    CountView _particle_bins;

    void allocate( const int ncell, const int nparticles )
    {
        _counts = CountView(
            Kokkos::view_alloc( Kokkos::WithoutInitializing, "counts" ),
            ncell );
        _offsets = OffsetView(
            Kokkos::view_alloc( Kokkos::WithoutInitializing, "offsets" ),
            ncell );
        _permutes = OffsetView(
            Kokkos::view_alloc( Kokkos::WithoutInitializing, "permutes" ),
            nparticles );
        // This is only used for iterating over the particles (not building the
        // permutaion vector).
        _particle_bins = CountView(
            Kokkos::view_alloc( Kokkos::WithoutInitializing, "counts" ),
            nparticles );
    }
};

/*!
  \brief Creation function for linked cell list.
  \return LinkedCellList.
*/
template <class PositionType,
          template <class, std::size_t, class...> class ArrayType,
          class... Args, class Scalar, std::size_t NumSpaceDim>
auto createLinkedCellList(
    PositionType positions,
#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_4
    const ArrayType<Scalar, NumSpaceDim, Args...> grid_delta,
    const ArrayType<Scalar, NumSpaceDim, Args...> grid_min,
    const ArrayType<Scalar, NumSpaceDim, Args...> grid_max
#else
    const ArrayType<Scalar, NumSpaceDim> grid_delta,
    const ArrayType<Scalar, NumSpaceDim> grid_min,
    const ArrayType<Scalar, NumSpaceDim> grid_max
#endif
)
{
    using memory_space = typename PositionType::memory_space;
    using scalar_type = typename PositionType::value_type;
    return LinkedCellList<memory_space, scalar_type, NumSpaceDim>(
        positions, grid_delta, grid_min, grid_max );
}

/*!
  \brief Creation function for linked cell list with partial range.
  \return LinkedCellList.
*/
template <class PositionType,
          template <class, std::size_t, class...> class ArrayType,
          class... Args, class Scalar, std::size_t NumSpaceDim>
auto createLinkedCellList(
    PositionType positions, const std::size_t begin, const std::size_t end,
#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_4
    const ArrayType<Scalar, NumSpaceDim, Args...> grid_delta,
    const ArrayType<Scalar, NumSpaceDim, Args...> grid_min,
    const ArrayType<Scalar, NumSpaceDim, Args...> grid_max
#else
    const ArrayType<Scalar, NumSpaceDim> grid_delta,
    const ArrayType<Scalar, NumSpaceDim> grid_min,
    const ArrayType<Scalar, NumSpaceDim> grid_max
#endif
)
{
    using memory_space = typename PositionType::memory_space;
    using scalar_type = typename PositionType::value_type;
    return LinkedCellList<memory_space, scalar_type, NumSpaceDim>(
        positions, begin, end, grid_delta, grid_min, grid_max );
}

/*!
  \brief Creation function for linked cell list with custom cutoff radius and
  cell ratio.
  \return LinkedCellList.
*/
template <class PositionType,
          template <class, std::size_t, class...> class ArrayType,
          class... Args, class Scalar, std::size_t NumSpaceDim>
auto createLinkedCellList(
    PositionType positions,
#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_4
    const ArrayType<Scalar, NumSpaceDim, Args...> grid_delta,
    const ArrayType<Scalar, NumSpaceDim, Args...> grid_min,
    const ArrayType<Scalar, NumSpaceDim, Args...> grid_max,
#else
    const ArrayType<Scalar, NumSpaceDim> grid_delta,
    const ArrayType<Scalar, NumSpaceDim> grid_min,
    const ArrayType<Scalar, NumSpaceDim> grid_max,
#endif
    const typename PositionType::value_type neighborhood_radius,
    const typename PositionType::value_type cell_size_ratio = 1.0 )
{
    using memory_space = typename PositionType::memory_space;
    using scalar_type = typename PositionType::value_type;
    return LinkedCellList<memory_space, scalar_type, NumSpaceDim>(
        positions, grid_delta, grid_min, grid_max, neighborhood_radius,
        cell_size_ratio );
}

/*!
  \brief Creation function for linked cell list with partial range and custom
  cutoff radius and/or cell ratio.
  \return LinkedCellList.
*/
template <class PositionType,
          template <class, std::size_t, class...> class ArrayType,
          class... Args, class Scalar, std::size_t NumSpaceDim>
auto createLinkedCellList(
    PositionType positions, const std::size_t begin, const std::size_t end,
#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_4
    const ArrayType<Scalar, NumSpaceDim, Args...> grid_delta,
    const ArrayType<Scalar, NumSpaceDim, Args...> grid_min,
    const ArrayType<Scalar, NumSpaceDim, Args...> grid_max,
#else
    const ArrayType<Scalar, NumSpaceDim> grid_delta,
    const ArrayType<Scalar, NumSpaceDim> grid_min,
    const ArrayType<Scalar, NumSpaceDim> grid_max,
#endif
    const typename PositionType::value_type neighborhood_radius,
    const typename PositionType::value_type cell_size_ratio = 1.0 )
{
    using memory_space = typename PositionType::memory_space;
    using scalar_type = typename PositionType::value_type;
    return LinkedCellList<memory_space, scalar_type, NumSpaceDim>(
        positions, begin, end, grid_delta, grid_min, grid_max,
        neighborhood_radius, cell_size_ratio );
}

/*!
  \brief Creation function for linked cell list.
  \return LinkedCellList.
*/
template <class PositionType>
auto createLinkedCellList(
    PositionType positions,
    const typename PositionType::value_type grid_delta[3],
    const typename PositionType::value_type grid_min[3],
    const typename PositionType::value_type grid_max[3] )
{
    using memory_space = typename PositionType::memory_space;
    using scalar_type = typename PositionType::value_type;
    return LinkedCellList<memory_space, scalar_type, 3>( positions, grid_delta,
                                                         grid_min, grid_max );
}

/*!
  \brief Creation function for linked cell list with partial range.
  \return LinkedCellList.
*/
template <class PositionType>
auto createLinkedCellList(
    PositionType positions, const std::size_t begin, const std::size_t end,
    const typename PositionType::value_type grid_delta[3],
    const typename PositionType::value_type grid_min[3],
    const typename PositionType::value_type grid_max[3] )
{
    using memory_space = typename PositionType::memory_space;
    using scalar_type = typename PositionType::value_type;
    return LinkedCellList<memory_space, scalar_type, 3>(
        positions, begin, end, grid_delta, grid_min, grid_max );
}

/*!
  \brief Creation function for linked cell list with custom cutoff radius and
  cell ratio.
  \return LinkedCellList.
*/
template <class PositionType>
auto createLinkedCellList(
    PositionType positions,
    const typename PositionType::value_type grid_delta[3],
    const typename PositionType::value_type grid_min[3],
    const typename PositionType::value_type grid_max[3],
    const typename PositionType::value_type neighborhood_radius,
    const typename PositionType::value_type cell_size_ratio = 1.0 )
{
    using memory_space = typename PositionType::memory_space;
    using scalar_type = typename PositionType::value_type;
    return LinkedCellList<memory_space, scalar_type, 3>(
        positions, grid_delta, grid_min, grid_max, neighborhood_radius,
        cell_size_ratio );
}

/*!
  \brief Creation function for linked cell list with partial range and custom
  cutoff radius and/or cell ratio.
  \return LinkedCellList.
*/
template <class PositionType>
auto createLinkedCellList(
    PositionType positions, const std::size_t begin, const std::size_t end,
    const typename PositionType::value_type grid_delta[3],
    const typename PositionType::value_type grid_min[3],
    const typename PositionType::value_type grid_max[3],
    const typename PositionType::value_type neighborhood_radius,
    const typename PositionType::value_type cell_size_ratio = 1.0 )
{
    using memory_space = typename PositionType::memory_space;
    using scalar_type = typename PositionType::value_type;
    return LinkedCellList<memory_space, scalar_type, 3>(
        positions, begin, end, grid_delta, grid_min, grid_max,
        neighborhood_radius, cell_size_ratio );
}

//---------------------------------------------------------------------------//
//! \cond Impl
template <typename>
struct is_linked_cell_list_impl : public std::false_type
{
};

template <typename MemorySpace, typename Scalar, std::size_t Dim>
struct is_linked_cell_list_impl<LinkedCellList<MemorySpace, Scalar, Dim>>
    : public std::true_type
{
};
//! \endcond

//! LinkedCellList static type checker.
template <class T>
struct is_linked_cell_list
    : public is_linked_cell_list_impl<typename std::remove_cv<T>::type>::type
{
};

//---------------------------------------------------------------------------//
/*!
  \brief Given a linked cell list permute positions.

  \tparam LinkedCellListType The linked cell list type.

  \tparam PositionType Positions type (AoSoA or Slice or Kokkos::View).

  \param linked_cell_list The linked cell list to permute the positions with.

  \param positions Positions to permute.
 */
template <class LinkedCellListType, class PositionType>
void permute(
    LinkedCellListType& linked_cell_list, PositionType& positions,
    typename std::enable_if<( is_linked_cell_list<LinkedCellListType>::value &&
                              ( is_aosoa<PositionType>::value ||
                                is_slice<PositionType>::value ||
                                Kokkos::is_view<PositionType>::value ) ),
                            int>::type* = 0 )
{
    permute( linked_cell_list.binningData(), positions );

    // Update internal state.
    linked_cell_list.update( true );

    linked_cell_list.storeParticleBins();
}

//---------------------------------------------------------------------------//
//! LinkedCellList NeighborList interface.
template <class MemorySpace, typename Scalar, std::size_t NumSpaceDim>
class NeighborList<LinkedCellList<MemorySpace, Scalar, NumSpaceDim>>
{
  public:
    //! Kokkos memory space.
    using memory_space = MemorySpace;
    //! Neighbor list type.
    using list_type = LinkedCellList<MemorySpace, Scalar, NumSpaceDim>;
    //! Spatial dimension
    static constexpr std::size_t num_space_dim = NumSpaceDim;

    //! Get the total number of neighbors across all particles.
    KOKKOS_INLINE_FUNCTION static std::size_t
    totalNeighbor( const list_type& list )
    {
        std::size_t total_n = 0;
        // Sum neighbors across all particles in range.
        for ( std::size_t p = list.getParticleBegin();
              p < list.getParticleEnd(); p++ )
            total_n += numNeighbor( list, p );
        return total_n;
    }

    //! Get the maximum number of neighbors per particles.
    KOKKOS_INLINE_FUNCTION
    static std::size_t maxNeighbor( const list_type& list )
    {
        std::size_t max_n = 0;
        // Max neighbors across all particles in range.
        for ( std::size_t p = list.getParticleBegin();
              p < list.getParticleEnd(); p++ )
            if ( numNeighbor( list, p ) > max_n )
                max_n = numNeighbor( list, p );
        return max_n;
    }

    //! Get the number of neighbors for a given particle index.
    template <std::size_t NSD = num_space_dim>
    KOKKOS_INLINE_FUNCTION static std::enable_if_t<3 == NSD, std::size_t>
    numNeighbor( const list_type& list, const std::size_t particle_index )
    {
        int total_count = 0;
        Kokkos::Array<int, 3> min;
        Kokkos::Array<int, 3> max;
        list.getStencilCells( list.getParticleBin( particle_index ), min, max );

        Kokkos::Array<int, 3> ijk;
        for ( int i = min[0]; i < max[0]; ++i )
            for ( int j = min[1]; j < max[1]; ++j )
                for ( int k = min[2]; k < max[2]; ++k )
                {
                    ijk = { i, j, k };
                    total_count += list.binSize( ijk );
                }

        return total_count;
    }

    //! Get the number of neighbors for a given particle index.
    template <std::size_t NSD = num_space_dim>
    KOKKOS_INLINE_FUNCTION static std::enable_if_t<2 == NSD, std::size_t>
    numNeighbor( const list_type& list, const std::size_t particle_index )
    {
        int total_count = 0;
        Kokkos::Array<int, 2> min;
        Kokkos::Array<int, 2> max;
        list.getStencilCells( list.getParticleBin( particle_index ), min, max );

        Kokkos::Array<int, 2> ij;
        for ( int i = min[0]; i < max[0]; ++i )
            for ( int j = min[1]; j < max[1]; ++j )
            {
                ij = { i, j };
                total_count += list.binSize( ij );
            }

        return total_count;
    }

    //! Get the id for a neighbor for a given particle index and the index of
    //! the neighbor relative to the particle.
    template <std::size_t NSD = num_space_dim>
    KOKKOS_INLINE_FUNCTION static std::enable_if_t<3 == NSD, std::size_t>
    getNeighbor( const list_type& list, const std::size_t particle_index,
                 const std::size_t neighbor_index )
    {
        std::size_t total_count = 0;
        std::size_t previous_count = 0;
        Kokkos::Array<int, 3> min;
        Kokkos::Array<int, 3> max;
        list.getStencilCells( list.getParticleBin( particle_index ), min, max );

        Kokkos::Array<int, 3> ijk;
        for ( int i = min[0]; i < max[0]; ++i )
            for ( int j = min[1]; j < max[1]; ++j )
                for ( int k = min[2]; k < max[2]; ++k )
                {
                    ijk = { i, j, k };

                    total_count += list.binSize( ijk );
                    // This neighbor is in this bin.
                    if ( total_count > neighbor_index )
                    {
                        int particle_id = list.binOffset( ijk ) +
                                          ( neighbor_index - previous_count );
                        return list.getParticle( particle_id );
                    }
                    // Update previous to all bins so far.
                    previous_count = total_count;
                }

        assert( total_count <= totalNeighbor( list ) );

        // Should never make it to this point.
        return 0;
    }

    //! Get the id for a neighbor for a given particle index and the index of
    //! the neighbor relative to the particle.
    template <std::size_t NSD = num_space_dim>
    KOKKOS_INLINE_FUNCTION static std::enable_if_t<2 == NSD, std::size_t>
    getNeighbor( const list_type& list, const std::size_t particle_index,
                 const std::size_t neighbor_index )
    {
        std::size_t total_count = 0;
        std::size_t previous_count = 0;
        Kokkos::Array<int, 2> min;
        Kokkos::Array<int, 2> max;
        list.getStencilCells( list.getParticleBin( particle_index ), min, max );

        // Loop over the cell stencil.
        Kokkos::Array<int, 2> ij;
        for ( int i = min[0]; i < max[0]; ++i )
            for ( int j = min[1]; j < max[1]; ++j )
            {
                ij = { i, j };

                total_count += list.binSize( ij );
                // This neighbor is in this bin.
                if ( total_count > neighbor_index )
                {
                    int particle_id = list.binOffset( ij ) +
                                      ( neighbor_index - previous_count );
                    return list.getParticle( particle_id );
                }
                // Update previous to all bins so far.
                previous_count = total_count;
            }

        assert( total_count <= totalNeighbor( list ) );

        // Should never make it to this point.
        return 0;
    }
};

} // end namespace Cabana

#endif // end CABANA_SORT_HPP
