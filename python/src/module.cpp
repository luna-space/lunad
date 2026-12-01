// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The Python module lunad._lunad (nanobind): the scalar dual lunad::Dual< double, lunad::Dynamic > as lunad.Dual, its
// arithmetic and comparisons, and lunad's elementary functions for duals and floats (docs/guide/python.md). The
// derivatives in one call, seeding and reading back are the package's own Python (python/lunad/__init__.py).

#include <cmath>
#include <cstddef>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/operators.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "lunad/dual.hpp"
#include "lunad/dynamic.hpp"
#include "lunad/format.hpp"
#include "lunad/real.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace
{

using D = lunad::Dual< double, lunad::Dynamic >;
using Array = nb::ndarray< nb::numpy, double, nb::ndim< 1 > >;

D make( double value, std::vector< double > derivatives )
{
    D r{ value };
    r.d.data = std::move( derivatives );
    return r;
}

// The derivative columns as a numpy array of their own.
Array columns_of( const D& x )
{
    auto* data = new std::vector< double >( x.d.data ); // NOLINT(cppcoreguidelines-owning-memory): the capsule owns it
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): the capsule owns the copy
    const nb::capsule owner( data, []( void* p ) noexcept { delete static_cast< std::vector< double >* >( p ); } );
    return Array( data->data(), { data->size() }, owner );
}

// c ** x for a constant c: c^x, its derivative c^x log( c ) x'.
D constant_to_the( double c, const D& x )
{
    const double value = std::pow( c, x.v );
    const double slope = value * std::log( c );
    D r{ value };
    r.d.resize( x.d.size() );
    for ( std::size_t i = 0; i < x.d.size(); ++i )
    {
        r.d[i] = slope * x.d[i];
    }
    return r;
}

std::string formatted( const D& x, const std::string& spec )
{
    return std::vformat( "{:" + spec + "}", std::make_format_args( x ) );
}

// An elementary function for duals and for floats: lunad::f's two instantiations, so that generic Python code runs on
// either.
template< class F >
void both( nb::module_& m, const char* name, F f, const char* doc )
{
    m.def( name, [f]( const D& x ) { return f( x ); }, "x"_a, doc );
    m.def( name, [f]( double x ) { return f( x ); }, "x"_a );
}

} // namespace

NB_MODULE( _lunad, m )
{
    m.doc() =
        "lunad's dual numbers (lunad::Dual< double, lunad::Dynamic >) and elementary functions; the package lunad "
        "adds the derivatives in one call.";
    m.attr( "__version__" ) = LUNAD_VERSION;

    // NOLINTBEGIN(misc-redundant-expression): nanobind binds an operator by writing it, nb::self + nb::self
    nb::class_< D >(
        m, "Dual",
        "A value and its derivatives with respect to the independent variables, one column each (any "
        "number, set at run time). Arithmetic and lunad's functions follow the chain rule; the value is "
        "bitwise that of the same computation in floats; comparisons compare values.\n\n"
        "Dual( value, derivatives=[] ), or Dual.variable( value, i, n ) for variable i of n." )
        .def(
            "__init__", []( D* self, double value, std::vector< double > derivatives )
            { new ( self ) D{ make( value, std::move( derivatives ) ) }; }, "value"_a,
            "derivatives"_a = std::vector< double >{} )
        .def_static(
            "variable",
            []( double value, std::size_t i, std::size_t n )
            {
                if ( i >= n )
                {
                    throw nb::value_error( std::format( "variable {} of {}: i must be below n", i, n ).c_str() );
                }
                return D::variable( value, i, n );
            },
            "value"_a, "i"_a, "n"_a,
            "Independent variable number i of n: the value, derivative 1 in column i and 0 in the others." )
        .def_prop_ro(
            "value", []( const D& x ) { return x.v; }, "The value." )
        .def_prop_ro(
            "derivatives", &columns_of, nb::rv_policy::automatic, "The derivative columns (a copy, as a numpy array)." )
        .def_prop_ro( "columns", &D::columns, "The number of derivative columns." )
        .def( -nb::self )
        .def( "__pos__", []( const D& x ) { return x; } )
        .def( nb::self + nb::self )
        .def( nb::self + double() )
        .def( double() + nb::self )
        .def( nb::self - nb::self )
        .def( nb::self - double() )
        .def( double() - nb::self )
        .def( nb::self * nb::self )
        .def( nb::self * double() )
        .def( double() * nb::self )
        .def( nb::self / nb::self )
        .def( nb::self / double() )
        .def( double() / nb::self )
        .def(
            "__pow__", []( const D& x, double p ) { return lunad::pow( x, p ); }, "p"_a,
            "x ** p for a constant exponent p." )
        .def(
            "__pow__", []( const D& x, const D& y ) { return lunad::pow( x, y ); }, "y"_a,
            "x ** y for a variable exponent y, x > 0." )
        .def(
            "__rpow__", []( const D& x, double c ) { return constant_to_the( c, x ); }, "c"_a,
            "c ** x for a constant base c." )
        .def( "__abs__", []( const D& x ) { return lunad::abs( x ); } )
        .def( nb::self < nb::self )
        .def( nb::self <= nb::self )
        .def( nb::self > nb::self )
        .def( nb::self >= nb::self )
        .def( nb::self < double() )
        .def( nb::self <= double() )
        .def( nb::self > double() )
        .def( nb::self >= double() )
        .def( "__eq__", []( const D& a, const D& b ) { return a == b; } )
        .def( "__eq__", []( const D& a, double b ) { return a == b; } )
        .def( "__ne__", []( const D& a, const D& b ) { return a != b; } )
        .def( "__ne__", []( const D& a, double b ) { return a != b; } )
        .def(
            "__repr__",
            []( const D& x )
            {
                std::string out = "Dual(" + nb::cast< std::string >( nb::repr( nb::float_( x.v ) ) ) + ", [";
                for ( std::size_t i = 0; i < x.columns(); ++i )
                {
                    out += ( i > 0 ? ", " : "" ) + nb::cast< std::string >( nb::repr( nb::float_( x.d[i] ) ) );
                }
                return out + "])";
            } )
        .def( "__str__", []( const D& x ) { return formatted( x, "" ); } )
        .def( "__format__", &formatted, "spec"_a )
        // numpy's functions on arrays of duals (object arrays) call the method of their own name.
        .def( "sqrt", []( const D& x ) { return lunad::sqrt( x ); } )
        .def( "cbrt", []( const D& x ) { return lunad::cbrt( x ); } )
        .def( "sin", []( const D& x ) { return lunad::sin( x ); } )
        .def( "cos", []( const D& x ) { return lunad::cos( x ); } )
        .def( "tan", []( const D& x ) { return lunad::tan( x ); } )
        .def( "arcsin", []( const D& x ) { return lunad::asin( x ); } )
        .def( "arccos", []( const D& x ) { return lunad::acos( x ); } )
        .def( "arctan", []( const D& x ) { return lunad::atan( x ); } )
        .def( "arctan2", []( const D& y, const D& x ) { return lunad::atan2( y, x ); } )
        .def( "arctan2", []( const D& y, double x ) { return lunad::atan2( y, D{ x } ); } )
        .def( "exp", []( const D& x ) { return lunad::exp( x ); } )
        .def( "log", []( const D& x ) { return lunad::log( x ); } )
        .def( "sinh", []( const D& x ) { return lunad::sinh( x ); } )
        .def( "cosh", []( const D& x ) { return lunad::cosh( x ); } )
        .def( "tanh", []( const D& x ) { return lunad::tanh( x ); } );
    // NOLINTEND(misc-redundant-expression)

    both( m, "sqrt", []( const auto& x ) { return lunad::sqrt( x ); }, "The square root." );
    both( m, "cbrt", []( const auto& x ) { return lunad::cbrt( x ); }, "The cube root." );
    both( m, "sin", []( const auto& x ) { return lunad::sin( x ); }, "The sine." );
    both( m, "cos", []( const auto& x ) { return lunad::cos( x ); }, "The cosine." );
    both( m, "tan", []( const auto& x ) { return lunad::tan( x ); }, "The tangent." );
    both( m, "asin", []( const auto& x ) { return lunad::asin( x ); }, "The arc sine." );
    both( m, "acos", []( const auto& x ) { return lunad::acos( x ); }, "The arc cosine." );
    both( m, "atan", []( const auto& x ) { return lunad::atan( x ); }, "The arc tangent." );
    both( m, "exp", []( const auto& x ) { return lunad::exp( x ); }, "The exponential." );
    both( m, "log", []( const auto& x ) { return lunad::log( x ); }, "The natural logarithm." );
    both( m, "sinh", []( const auto& x ) { return lunad::sinh( x ); }, "The hyperbolic sine." );
    both( m, "cosh", []( const auto& x ) { return lunad::cosh( x ); }, "The hyperbolic cosine." );
    both( m, "tanh", []( const auto& x ) { return lunad::tanh( x ); }, "The hyperbolic tangent." );
    both(
        m, "abs", []( const auto& x ) { return lunad::abs( x ); },
        "The absolute value (its derivative's sign from the value's, +1 at 0)." );
    both( m, "square", []( const auto& x ) { return lunad::square( x ); }, "x * x, bitwise." );
    both( m, "cube", []( const auto& x ) { return lunad::cube( x ); }, "( x * x ) * x, bitwise." );

    m.def(
        "atan2", []( const D& y, const D& x ) { return lunad::atan2( y, x ); }, "y"_a, "x"_a,
        "The angle of ( x, y ): atan( y / x ) in the right quadrant." );
    m.def( "atan2", []( const D& y, double x ) { return lunad::atan2( y, D{ x } ); }, "y"_a, "x"_a );
    m.def( "atan2", []( double y, const D& x ) { return lunad::atan2( D{ y }, x ); }, "y"_a, "x"_a );
    m.def( "atan2", []( double y, double x ) { return lunad::atan2( y, x ); }, "y"_a, "x"_a );
    m.def(
        "pow", []( const D& x, double p ) { return lunad::pow( x, p ); }, "x"_a, "p"_a,
        "x ** p for a constant exponent p." );
    m.def(
        "pow", []( const D& x, const D& y ) { return lunad::pow( x, y ); }, "x"_a, "y"_a,
        "x ** y for a variable exponent y, x > 0." );
    m.def( "pow", []( double c, const D& x ) { return constant_to_the( c, x ); }, "c"_a, "x"_a );
    m.def( "pow", []( double x, double p ) { return lunad::pow( x, p ); }, "x"_a, "p"_a );
}
