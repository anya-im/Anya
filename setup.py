from setuptools import find_packages, setup


def _requires_from_file():
    return open("requirements.txt").read().splitlines()


setup(
    name='anya',
    version='0.2.0',
    packages=find_packages(),
    include_package_data=True,
    zip_safe=False,
    install_requires=_requires_from_file(),
    entry_points={
        "console_scripts": [
            "anya = anya.server:run",
        ]
    },
    url='https://github.com/anya-im/Anya',
    license='Apache 2.0',
    author='Masahiko Hashimoto',
    author_email='tsukimi@shikatsuki.cafe',
    description=''
)
