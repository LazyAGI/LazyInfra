#pragma once

#include "common/storage.hpp"

namespace costmodel::columns {

template<class T, class Buffer = std::vector<T>>
Buffer allocate(Budget& budget, Id count, const char* point = "column.allocate") {
    Id bytes = product(count, sizeof(T));
    auto allocation = budget.allocate(point, std::is_same_v<Buffer, Storage<T>> ? storage_bytes(bytes) : bytes);
    Buffer data(count);
    static_assert(std::is_integral_v<T> || std::is_same_v<T, std::byte>);
    touch_pages(data.data(), bytes);
    budget.allocated = add(budget.allocated, bytes);
    return data;
}

inline Id capacity_bytes(const void* data, [[maybe_unused]] Id fallback) {
    if (!data) return 0;
#ifdef __APPLE__
    return malloc_size(data);
#elif defined(__linux__)
    return malloc_usable_size(const_cast<void*>(data));
#else
    return fallback;
#endif
}

// A borrowed input is used only during construction. memcpy also supports
// packed input that has no typed C++ object at the element address.
struct Input {
    const std::byte* data = nullptr;
    Id size = 0;
    unsigned width = 1;

    // Only private, single-use builder buffers transfer ownership on seal.
    Storage<std::byte>* transfer = nullptr;

    Input() = default;
    Input(std::span<const std::byte> bytes, unsigned width)
        : data(bytes.data()), width(width) {
        if (!std::has_single_bit(width) || width > 8 || bytes.size() % width)
            throw std::invalid_argument("column width");
        size = bytes.size() / width;
    }
    Input(std::span<const Id> ids) : Input(std::as_bytes(ids), 8) {}
    Input(const std::vector<Id>& ids) : Input(std::span<const Id>(ids)) {}

    static Id read(const std::byte* ptr, unsigned width) {
        switch (width) {
            case 1: return std::to_integer<uint8_t>(*ptr);
            case 2: { uint16_t v; std::memcpy(&v, ptr, 2); return v; }
            case 4: { uint32_t v; std::memcpy(&v, ptr, 4); return v; }
            default: { Id v; std::memcpy(&v, ptr, 8); return v; }
        }
    }
    Id operator[](Id i) const {
        if (i >= size) throw std::out_of_range("column index");
        return read(data + width * i, width);
    }
    Id lower_bound(Id value, Id first, Id last) const {
        while (first < last) {
            Id mid = first + (last-first)/2;
            if ((*this)[mid] < value) first = mid+1;
            else last = mid;
        }
        return first;
    }
    Id maximum() const {
        Id result = 0;
        for (Id i = 0; i < size; ++i) result = std::max(result, (*this)[i]);
        return result;
    }
    Id sentinel() const { return NO_ID >> (64 - 8 * width); }
};

inline void write_column(Storage<std::byte>& dest, unsigned width, Id index, Id value) {
    auto source = reinterpret_cast<const std::byte*>(&value);
    if constexpr (std::endian::native == std::endian::big) source += sizeof(value)-width;
    std::memcpy(dest.data()+index*width, source, width);
}

class Dense {
    Storage<std::byte> data_;
    unsigned width_ = 1;

public:
    Dense() = default;
    Dense(const Dense&) = delete;
    Dense(Dense&&) noexcept = default;
    Dense& operator=(Dense&&) noexcept = default;
    Dense(Budget& budget, Id size, Id maximum, unsigned minimum = 1,
          const char* point = "column.allocate") {
        budget.check("column.width");
        width_ = std::max(width_for(maximum), minimum);
        if (width_ > 8 || !std::has_single_bit(width_)) throw std::invalid_argument("minimum width");
        data_ = allocate<std::byte, Storage<std::byte>>(budget, product(size, width_), point);
    }
    Dense(Budget& budget, Input values, unsigned minimum = 1) {
        if (values.transfer && values.width >= minimum) {
            if (values.data != values.transfer->data() || values.transfer->size() != product(values.size, values.width))
                throw std::invalid_argument("stale column transfer");
            budget.allocated = add(budget.allocated, product(values.size, values.width));
            data_ = std::move(*values.transfer);
            width_ = values.width;
            return;
        }
        *this = Dense(budget, values.size, values.maximum(), minimum);
        for (Id i = 0; i < values.size; ++i) set(i, values[i]);
    }
    Input view() const { return Input(data_, width_); }
    Id operator[](Id i) const {
        // Width and alignment are validated when a column is built or adopted.
        if (i >= size()) throw std::out_of_range("column index");
        return Input::read(data_.data() + width_ * i, width_);
    }
    unsigned width() const { return width_; }
    Id size() const { return data_.size() / width_; }
    Id bytes() const { return data_.size(); }
    Id capacity() const {
        if (direct_storage(data_.capacity())) return storage_bytes(data_.capacity());
        return capacity_bytes(data_.data(), data_.capacity());
    }

    void set(Id i, Id value) {
        if (i >= size()) throw std::out_of_range("column write");
        if (value > view().sentinel()) throw std::overflow_error("column value");
        write_column(data_, width_, i, value);
    }

    // CSR counts start one slot to the right. During the fill, each
    // prefix doubles as the write cursor for its own segment.
    void prefix() {
        for (Id i = 1; i < size(); ++i) set(i, add((*this)[i-1], (*this)[i]));
    }
    Id advance(Id i) {
        Id pos = (*this)[i];
        set(i, pos+1);
        return pos;
    }
    void restore_offsets() {
        for (Id i = size()-1; i; --i) set(i, (*this)[i-1]);
        set(0, 0);
    }

    void grow(Budget& budget, Id maximum) {
        if (width_for(maximum) <= width_) return;
        Dense promoted(budget, size(), maximum, 1, "column.promote");
        for (Id i = 0; i < size(); ++i) promoted.set(i, (*this)[i]);
        *this = std::move(promoted);
    }
};

struct Slice {
    const Dense* values = nullptr;
    Id first = 0, last = 0;
    Id size() const { return last - first; }
    Id operator[](Id i) const {
        if (i >= size()) throw std::out_of_range("CSR index");
        return (*values)[first + i];
    }
    struct Cursor {
        const Dense* values;
        Id pos;
        Id operator*() const { return (*values)[pos]; }
        void operator++() { ++pos; }
        bool operator!=(Cursor end) const { return pos != end.pos; }
    };
    Cursor begin() const { return {values, first}; }
    Cursor end() const { return {values, last}; }
};

}  // namespace costmodel::columns
