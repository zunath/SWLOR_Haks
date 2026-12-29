"""Keep static chest lights and Leather 2 gauntlets through tint regeneration."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import GenerateTintMapAssets as tint
import HavocGlowAssets as glow


class HavocGlowTests(unittest.TestCase):
    def test_regeneration_keeps_gauntlet_shader_and_single_leather2_parameter(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'pmh0_forer282.mtr'
            path.write_text('renderhint NormalAndSpecMapped\ncustomshaderVS vslit_sm_nm\ntexture1 bracer_n\ntexture5 bracer_i\nparameter float glowLayer 5.0\nparameter float glowLayer 7.0\n')
            with patch.object(tint,'source_mtr_paths',return_value=[]), patch.object(tint,'source_shader_config_lines',return_value=[]):
                text=tint.tint_material_text(path,path.stem,'mask',746,746)
            self.assertIn('customshaderFS fs_hav_emit\n',text)
            self.assertEqual(text.count('parameter float glowLayer'),1)
            self.assertIn('parameter float glowLayer 7.0\n',text)
            self.assertIn('texture1 bracer_n\n',text)
            self.assertIn('texture5 bracer_i\n',text)
            path.write_text(text)
            self.assertEqual(tint.check_tint_mtr_structure(path),[])

    def test_chest_and_unrelated_mapped_materials_keep_standard_shader(self):
        for name in ('pmh0_chest316','pfh0_chest316','pfh0_chest317','pmh0_forer281'):
            self.assertEqual(tint.tint_fragment_shader(name,['texture1 normal']),tint.TINT_MAPPED_FRAGMENT_SHADER)

    def test_overlay_catalog_requires_explicit_binding_and_havoc_slot(self):
        models={name:Path(name) for name in ('pmh0_forer282','pfh0_forel282','pmo0_forer281','pmh0_chest316','pma0_forer282','pfg0_forel282')}
        def bindings(path):
            return [('troopbracer',None)] if path.name=='pfh0_forel282' else [('troopbracer','troopbracer')]*2
        self.assertEqual(glow.model_rows(models,bindings),[('pmh0_forer282','troopbracer',(7,))])

    def test_static_chest_shader_uses_authored_emission_without_dye_lookup(self):
        root=Path(__file__).resolve().parents[1]
        shader=(root/'sw_shader/fs_hav_static.shd').read_text().split('void main ()',1)[1]
        self.assertIn('texture2D(texUnit5, vTexCoords.xy).rgb * LampRegion',shader)
        self.assertNotIn('ResolveTintColor',shader)
        self.assertEqual(glow.validate(root),[])


    def test_undyed_materials_stay_on_the_coat_list(self):
        # Dropping one from both the list and progfxcoat.2da would leave it uncoated by stoneskin.
        expected={'havoc_box':'p{}{}0_chest316','ad_fh_neck012':'pf{1}0_neck012','ad_mh_neck012':'pm{1}0_neck012'}
        expected={material:{model.format(gender,race) for gender in 'fm' for race in 'deho'} for material,model in expected.items()}
        self.assertEqual({material:set(models) for material,models in glow.COAT_ONLY_MATERIALS.items()},expected)
        root=Path(__file__).resolve().parents[1]
        rows=[tuple(line.split()[1:3]) for line in (root/'sw_2da'/'progfxcoat.2da').read_text().splitlines()[3:]]
        self.assertEqual(sorted(rows),sorted((model,material) for material,models in expected.items() for model in models))

    def test_coat_only_materials_are_bound_by_their_models(self):
        root=Path(__file__).resolve().parents[1]
        for material,models in glow.COAT_ONLY_MATERIALS.items():
            for model in models:
                bindings=tint.read_model_material_bindings(next(root.glob(f'sw_pt_*/{model}.mdl')))
                self.assertIn(material,{bound for _,bound in bindings},model)

    def test_static_chest_shader_takes_the_coat_and_keeps_the_lamp(self):
        root=Path(__file__).resolve().parents[1]
        shader=(root/'sw_shader/fs_hav_static.shd').read_text()
        self.assertIn('uniform float progFxCoat;',shader)
        main=shader.split('void main ()',1)[1]
        self.assertLess(main.index('SampleProgFxCoat'),main.index('ApplyHavocShader(emission)'))


if __name__=='__main__': unittest.main()
