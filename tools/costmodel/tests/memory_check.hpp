// Included in the memory test translation unit with the private pool definitions.
void Memory::check_indices() const {
    for (auto& [location, domain] : state_->domains) {
        for (auto& [name, pool] : domain.pools) {
            require(pool.sizes.size() == pool.addresses.size(), "free index count");
            Id free = 0;
            Address prior{NO_ID, 0};
            for (auto [address, length] : pool.addresses) {
                auto [segment, offset] = address;
                require(length && add(offset, length) <= pool.segments.at(segment), "free range");
                require(prior.first != segment || prior.second < offset, "unmerged neighbours");
                require(pool.sizes.contains({length, segment, offset}), "free index mismatch");
                prior = {segment, offset + length};
                free = add(free, length);
            }
            require(add(free, pool.in_use) == pool.reserved, "pool conservation");
        }
    }
}
