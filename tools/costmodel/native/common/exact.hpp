#pragma once

#include <algorithm>
#include <bit>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <variant>

#include <boost/multiprecision/cpp_int.hpp>

#include "common/dense.hpp"

namespace costmodel {

using Integer = boost::multiprecision::cpp_int;
using Rational = boost::multiprecision::cpp_rational;

// Canonical fractions. The fast representation excludes INT64_MIN so negation
// and gcd are always defined. Only immutable wide values need a heap allocation.
class Exact {
    friend class Arithmetic;
    friend class ObservationText;
    struct Small {
        int64_t num;
        int64_t den;
    };
    using Wide = std::shared_ptr<const Rational>;
    std::variant<Small, Wide> value_;

    explicit Exact(Small value) : value_(value) {}
    explicit Exact(Rational value) : value_(std::make_shared<const Rational>(std::move(value))) {}
    const Small* small() const { return std::get_if<Small>(&value_); }
    size_t limbs() const {
        if (small()) return 2;
        const auto& rational = std::get<Wide>(value_)->backend();
        return size_t(rational.num().size()) + rational.denom().size();
    }

public:
    Exact() : value_(Small{0, 1}) {}

    friend std::ostream& operator<<(std::ostream& out, const Exact& value) {
        if (auto s = value.small()) return out << s->num << '/' << s->den;
        const auto& wide = *std::get<Wide>(value.value_);
        return out << numerator(wide) << '/' << denominator(wide);
    }
    Rational rational() const {
        if (auto s = small()) return Rational(s->num, s->den);
        return *std::get<Wide>(value_);
    }
    bool zero() const { return small() && small()->num == 0; }
    bool compact() const { return small() != nullptr; }
    bool unit() const {
        auto s = small();
        return s && s->num == 1 && s->den == 1;
    }
    int64_t integer_or(int64_t fallback) const {
        auto s = small();
        return s && s->den == 1 ? s->num : fallback;
    }
    uint64_t as_count() const {
        if (auto s = small()) {
            if (s->num >= 0 && s->den == 1) return static_cast<uint64_t>(s->num);
        } else {
            const auto& value = *std::get<Wide>(value_);
            if (value >= 0 && value <= UINT64_MAX && denominator(value) == 1)
                return numerator(value).convert_to<uint64_t>();
        }
        throw std::overflow_error("not an unsigned 64-bit count");
    }
};

// Private to a run. The diagnostics include reductions back to the compact
// form, even when the intermediate required arbitrary precision.
class Arithmetic {
    columns::Budget* budget_ = nullptr;
    static constexpr int64_t limit = std::numeric_limits<int64_t>::max();
    using Clock = std::chrono::steady_clock;
    struct WideScope {
        Arithmetic& stats;
        Clock::time_point start = Clock::now();
        explicit WideScope(Arithmetic& arithmetic, size_t limbs = 4) : stats(arithmetic) {
            if (!stats.budget_) return;
            // Reserve room for the result, cross-products, reduced operands
            // and gcd/division scratch before crossing into multiprecision.
            auto bytes = columns::product(columns::add(limbs, 4), 32 * sizeof(uint64_t));
            stats.budget_->check("exact.wide", bytes);
        }
        ~WideScope() {
            ++stats.wide_ops;
            stats.wide_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - start).count();
        }
    };

    Exact reduced(int64_t num, int64_t den) {
        auto magnitude = static_cast<uint64_t>(std::abs(num)) | static_cast<uint64_t>(den);
        max_bits = std::max<size_t>(max_bits, std::bit_width(magnitude));
        return Exact(Exact::Small{num, den});
    }

    Exact pack(Rational value) {
        auto num = numerator(value);
        auto den = denominator(value);
        if (num >= -limit && num <= limit && den <= limit)
            return reduced(num.convert_to<int64_t>(), den.convert_to<int64_t>());
        max_bits = std::max({max_bits, msb(abs(num)) + 1, msb(den) + 1});
        ++wide_values;
        return Exact(std::move(value));
    }

#if defined(__SIZEOF_INT128__)
    using Product = __int128;

    // Durations and their resource rates often share a large factor.
    // Read at most 127 magnitude bits without allocating a temporary
    // cpp_int. Keep the heap path and its budget check for larger work.
    struct Fraction {
        Product num, den;

        static bool read_part(const auto& part, Product& target) {
            using Limb = boost::multiprecision::limb_type;
            constexpr auto width = std::numeric_limits<Limb>::digits;
            if (part.size() > 128 / width) return false;
            unsigned __int128 value = 0;
            for (auto i = part.size(); i > 0; --i)
                value = (value << width) | part.limbs()[i-1];
            if (value >> 127) return false;
            target = static_cast<Product>(value);
            if (part.sign()) target = -target;
            return true;
        }

        bool read(const Exact& value) {
            if (auto s = value.small()) {
                num = s->num;
                den = s->den;
                return true;
            }
            const auto& r = std::get<Exact::Wide>(value.value_)->backend();
            return read_part(r.num(), num) && read_part(r.denom(), den);
        }
    };

    static Product factor(Product num, Product den) {
        if (num < 0) num = -num;
        while (den) {
            auto rem = num % den;
            num = den;
            den = rem;
        }
        return num;
    }

    // Cross-cancel first. Return only if the reduced result can be
    // represented by Small; otherwise the normal wide guards still apply.
    bool compact_product(const Exact& left, const Exact& right, bool divide, Exact& out) {
        Fraction a, b;
        if (!a.read(left) || !b.read(right)) return false;
        if (divide) {
            std::swap(b.num, b.den);
            if (b.den < 0) {
                b.num = -b.num;
                b.den = -b.den;
            }
        }
        Product first = factor(a.num, b.den);
        Product second = factor(b.num, a.den);
        int64_t num, den;
        if (__builtin_mul_overflow(a.num / first, b.num / second, &num) || num < -limit ||
            __builtin_mul_overflow(a.den / second, b.den / first, &den)) return false;
        out = reduced(num, den);
        return true;
    }

    Exact reduced(Product num, Product den) {
        if (num >= -limit && num <= limit && den <= limit)
            return reduced(static_cast<int64_t>(num), static_cast<int64_t>(den));
        WideScope timer{*this};
        return pack(Rational(Integer(num), Integer(den)));
    }
#endif

    Exact sum(const Exact& left, const Exact& right, bool subtract) {
#if defined(__SIZEOF_INT128__)
        auto a = left.small();
        auto b = right.small();
        if (a && b) {
            if (!b->num) return reduced(a->num, a->den);
            if (!a->num) return reduced(subtract ? -b->num : b->num, b->den);
            if (a->den == 1 && b->den == 1)
                return reduced(Product(a->num) + (subtract ? -b->num : b->num), Product{1});
            int64_t common = std::gcd(a->den, b->den);
            int64_t scale = b->den / common;
            // Both products have magnitude < 2^126. Their sum fits signed
            // 128 bits and only factors of the shared denominator can remain.
            int64_t rhs = subtract ? -b->num : b->num;
            Product num = Product(a->num) * scale + Product(rhs) * (a->den / common);
            int64_t gcd = common == 1 ? 1 : std::gcd(int64_t(num % common), common);
            return reduced(num / gcd, Product(a->den / gcd) * scale);
        }
#endif
        WideScope timer{*this, left.limbs()+right.limbs()};
        Rational value = left.rational();
        if (subtract) value -= right.rational();
        else value += right.rational();
        return pack(std::move(value));
    }

    Exact product(const Exact& left, const Exact& right, bool divide) {
        if (divide && right.zero()) throw std::domain_error("exact division by zero");
#if defined(__SIZEOF_INT128__)
        auto a = left.small();
        auto b = right.small();
        if (a && b) {
            int64_t num = divide ? b->den : b->num;
            int64_t den = divide ? b->num : b->den;
            if (den < 0) {
                num = -num;
                den = -den;
            }
            if (!a->num || !num) return reduced(int64_t{0}, int64_t{1});
            if (num == 1 && den == 1) return reduced(a->num, a->den);
            if (a->num == 1 && a->den == 1) return reduced(num, den);
            if (a->den == 1 && den == 1) return reduced(Product(a->num) * num, Product{1});
            int64_t first = std::gcd(a->num, den);
            int64_t second = std::gcd(num, a->den);
            return reduced(Product(a->num / first) * (num / second),
                           Product(a->den / second) * (den / first));
        }
        Exact value;
        if (compact_product(left, right, divide, value)) return value;
#endif
        WideScope timer{*this, left.limbs()+right.limbs()};
        Rational result = left.rational();
        if (divide) result /= right.rational();
        else result *= right.rational();
        return pack(std::move(result));
    }

public:
    Arithmetic() = default;
    explicit Arithmetic(columns::Budget& budget) : budget_(&budget) {}
    uint64_t wide_ops = 0;
    uint64_t wide_values = 0;
    uint64_t wide_ns = 0;
    size_t max_bits = 0;

    template<std::integral Num, std::integral Den = int64_t>
    Exact make(Num numerator, Den denominator = 1) {
        if (!std::in_range<int64_t>(numerator) || !std::in_range<int64_t>(denominator))
            return make(Integer(numerator), Integer(denominator));
        int64_t num = numerator;
        int64_t den = denominator;
        if (den == 0) throw std::domain_error("zero denominator");
        if (num < -limit || den < -limit) return make(Integer(num), Integer(den));
        if (den == 1) return reduced(num, den);
        auto factor = std::gcd(num, den);
        if (den < 0) factor = -factor;
        return reduced(num / factor, den / factor);
    }

    Exact make(const Integer& num, const Integer& den) {
        WideScope timer{*this, size_t(num.backend().size())+den.backend().size()};
        if (den == 0) throw std::domain_error("zero denominator");
        if (den < 0) return pack(Rational(Integer(-num), Integer(-den)));
        return pack(Rational(num, den));
    }

    Exact add(const Exact& a, const Exact& b) { return sum(a, b, false); }
    Exact sub(const Exact& a, const Exact& b) { return sum(a, b, true); }
    Exact mul(const Exact& a, const Exact& b) { return product(a, b, false); }
    Exact div(const Exact& a, const Exact& b) { return product(a, b, true); }

    // For a discarded nonnegative product, reduction can only narrow
    // these bounds. A successful check preserves wide guards and max_bits.
    bool product_within_width(const Exact& left, const Exact& right) const {
#if defined(__SIZEOF_INT128__)
        auto a = left.small();
        auto b = right.small();
        if (!a || !b || a->num < 0 || b->num < 0) return false;
        Product bound = Product{1} << std::min<size_t>(max_bits, 63);
        return Product(a->num) * b->num < bound && Product(a->den) * b->den < bound;
#else
        return false;
#endif
    }

    int compare(const Exact& left, const Exact& right) {
#if defined(__SIZEOF_INT128__)
        auto a = left.small();
        auto b = right.small();
        if (a && b) {
            Product x = Product(a->num) * b->den;
            Product y = Product(b->num) * a->den;
            return (x > y) - (x < y);
        }
        Fraction x, y;
        Product lhs, rhs;
        if (x.read(left) && y.read(right) &&
            !__builtin_mul_overflow(x.num, y.den, &lhs) && !__builtin_mul_overflow(y.num, x.den, &rhs))
            return (lhs > rhs) - (lhs < rhs);
#endif
        WideScope timer{*this, left.limbs()+right.limbs()};
        return left.rational().compare(right.rational());
    }

    Exact ceil(const Exact& value) {
        if (auto s = value.small()) {
            // A positive remainder implies den >= 2, leaving room for +1.
            return reduced(s->num / s->den + (s->num % s->den > 0), int64_t{1});
        }
#if defined(__SIZEOF_INT128__)
        Fraction x;
        if (x.read(value)) {
            Product rounded = x.num / x.den + (x.num % x.den > 0);
            if (rounded >= -limit && rounded <= limit)
                return reduced(static_cast<int64_t>(rounded), int64_t{1});
        }
#endif
        WideScope timer{*this, value.limbs()};
        auto fraction = value.rational();
        Integer quotient, remainder;
        divide_qr(numerator(fraction), denominator(fraction), quotient, remainder);
        if (remainder > 0) ++quotient;
        return pack(Rational(quotient));
    }
};

}  // namespace costmodel
