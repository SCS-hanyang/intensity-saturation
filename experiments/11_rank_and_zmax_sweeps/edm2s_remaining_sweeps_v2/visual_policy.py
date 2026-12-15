"""Empirical frequency screen implementing the user's speed-first preference."""
LIMITS = dict(large_lpips_above=.1, large_ssim_below=.9,
              large_fraction_max=.02, lpips_mean_max=.01,
              lpips_p95_max=.05, ssim_mean_min=.98)


def assess(per_image, summary):
    if not per_image:
        return dict(accepted=False, reason='No paired evidence')
    large = [r for r in per_image if r['lpips'] > LIMITS['large_lpips_above']
             or r['ssim'] < LIMITS['large_ssim_below']]
    fraction = len(large) / len(per_image)
    accepted = (fraction <= LIMITS['large_fraction_max']
                and summary['lpips_mean'] <= LIMITS['lpips_mean_max']
                and summary['lpips_p95'] <= LIMITS['lpips_p95_max']
                and summary['ssim_mean'] >= LIMITS['ssim_mean_min'])
    return dict(accepted=bool(accepted), n_pairs=len(per_image),
                large_count=len(large), large_fraction=fraction,
                large_examples=large, limits=LIMITS)
